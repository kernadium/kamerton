/** Number-format teaching controls. These are not engine capability or conformance claims. */
export const formats = {
  fp32: {name: 'FP32', exponentBits: 8, fractionBits: 23, bias: 127, rule: 'ieee'},
  bf16: {name: 'BF16', exponentBits: 8, fractionBits: 7, bias: 127, rule: 'ieee'},
  fp16: {name: 'FP16', exponentBits: 5, fractionBits: 10, bias: 15, rule: 'ieee'},
  e4m3fn: {name: 'FP8 E4M3FN', exponentBits: 4, fractionBits: 3, bias: 7, rule: 'fn'},
  e5m2: {name: 'FP8 E5M2', exponentBits: 5, fractionBits: 2, bias: 15, rule: 'ieee'},
  e4m3fnuz: {name: 'FP8 E4M3FNUZ', exponentBits: 4, fractionBits: 3, bias: 8, rule: 'fnuz'},
  e5m2fnuz: {name: 'FP8 E5M2FNUZ', exponentBits: 5, fractionBits: 2, bias: 16, rule: 'fnuz'},
  tf32: {name: 'TF32 grid', exponentBits: 8, fractionBits: 10, bias: 127, rule: 'ieee', storageBits: 32, storageNote: '32 (FP32 container)'},
  int8: {name: 'INT8', integerBits: 8},
  int4: {name: 'INT4', integerBits: 4},
};

export function formatFacts(format) {
  if (format.integerBits) return {bits: format.integerBits, storageBits: format.integerBits,
    storageNote: String(format.integerBits), distinctFinite: 2 ** format.integerBits,
    maximum: 2 ** (format.integerBits - 1) - 1, minimum: -(2 ** (format.integerBits - 1)), stepAtOne: 1};
  const bits = 1 + format.exponentBits + format.fractionBits;
  const storageBits = format.storageBits ?? bits;
  const storageNote = format.storageNote ?? String(storageBits);
  const exponentMaximum = 2 ** format.exponentBits - 1;
  const nanCount = format.rule === 'ieee' ? 2 * (2 ** format.fractionBits - 1) : format.rule === 'fn' ? 2 : 1;
  const infinityCount = format.rule === 'ieee' ? 2 : 0;
  const zeroCount = format.rule === 'fnuz' ? 1 : 2;
  const maximumExponent = exponentMaximum - (format.rule === 'ieee' ? 1 : 0) - format.bias;
  const maximum = (2 - (format.rule === 'fn' ? 2 : 1) * 2 ** -format.fractionBits) * 2 ** maximumExponent;
  return {bits, storageBits, storageNote, significandPrecision: 1 + format.fractionBits,
    distinctFinite: 2 ** bits - nanCount - infinityCount - (zeroCount - 1), maximum,
    minimumNormal: 2 ** (1 - format.bias), minimumSubnormal: 2 ** (1 - format.bias - format.fractionBits),
    stepAtOne: 2 ** -format.fractionBits, integersThrough: 2 ** (format.fractionBits + 1),
    nanCount, infinityCount, zeroCount};
}

export function nearestEven(value) {
  const lower = Math.floor(value);
  const remainder = value - lower;
  return remainder > 0.5 ? lower + 1 : remainder < 0.5 ? lower : lower % 2 === 0 ? lower : lower + 1;
}

function floorBinaryExponent(value) {
  const storage = new DataView(new ArrayBuffer(8));
  storage.setFloat64(0, value, false);
  const exponent = (storage.getUint32(0, false) >>> 20) & 0x7ff;
  if (exponent) return exponent - 1023;
  storage.setFloat64(0, value * 2 ** 64, false);
  return ((storage.getUint32(0, false) >>> 20) & 0x7ff) - 1023 - 64;
}

function roundInteger(value, format) {
  const minimum = -(2 ** (format.integerBits - 1));
  const maximum = 2 ** (format.integerBits - 1) - 1;
  if (Number.isNaN(value)) return {value: NaN, bits: null, status: 'unrepresentable'};
  const rounded = Number.isFinite(value) ? nearestEven(value) : value;
  const bounded = Math.max(minimum, Math.min(maximum, rounded)) || 0;
  const bits = (bounded + 2 ** format.integerBits) % 2 ** format.integerBits;
  return {value: bounded, bits, status: rounded < minimum || rounded > maximum ? 'overflow' :
    bounded === value ? 'exact' : bounded === 0 && value !== 0 ? 'zero' : 'rounded'};
}

export function roundFormat(value, format) {
  if (format.integerBits) return roundInteger(value, format);
  const facts = formatFacts(format);
  const exponentMaximum = 2 ** format.exponentBits - 1;
  const nanBits = format.rule === 'ieee' ? exponentMaximum * 2 ** format.fractionBits + 2 ** (format.fractionBits - 1) :
    format.rule === 'fn' ? 2 ** (facts.bits - 1) - 1 : 2 ** (facts.bits - 1);
  if (Number.isNaN(value)) return {value: NaN, bits: nanBits, status: 'nan'};
  const negative = value < 0 || Object.is(value, -0);
  const sign = negative ? 2 ** (format.exponentBits + format.fractionBits) : 0;
  const magnitude = Math.abs(value);
  const overflow = () => format.rule === 'ieee' ?
    {value: negative ? -Infinity : Infinity, bits: sign + exponentMaximum * 2 ** format.fractionBits, status: 'overflow'} :
    {value: NaN, bits: format.rule === 'fn' ? sign + nanBits : nanBits, status: 'overflow'};
  if (magnitude === Infinity) return overflow();
  if (magnitude === 0) return {value: format.rule === 'fnuz' ? 0 : value, bits: format.rule === 'fnuz' ? 0 : sign, status: 'exact'};
  const minimumExponent = 1 - format.bias;
  const quantum = 2 ** (Math.max(floorBinaryExponent(magnitude), minimumExponent) - format.fractionBits);
  const rounded = nearestEven(magnitude / quantum) * quantum;
  if (rounded > facts.maximum) return overflow();
  if (rounded === 0) return {value: format.rule === 'fnuz' ? 0 : negative ? -0 : 0, bits: format.rule === 'fnuz' ? 0 : sign, status: 'zero'};
  const exponent = floorBinaryExponent(rounded);
  const bits = rounded < facts.minimumNormal ? rounded / facts.minimumSubnormal :
    (exponent + format.bias) * 2 ** format.fractionBits + rounded / 2 ** (exponent - format.fractionBits) - 2 ** format.fractionBits;
  return {value: negative ? -rounded : rounded, bits: bits + sign,
    status: rounded === magnitude ? 'exact' : rounded < facts.minimumNormal ? 'subnormal' : 'rounded'};
}

export function representableSteps(format, count = 16, start = 1) {
  if(!Number.isFinite(start)||!Number.isSafeInteger(count)||count<1)throw new Error('Finite start and positive whole step count required');
  const facts = formatFacts(format);
  start = Math.min(facts.maximum, Math.abs(start));
  const values=[];
  let current=roundFormat(start,format).value;
  for(let index=0;index<Math.min(128,count)&&current<=facts.maximum;index+=1){
    values.push(current);
    const quantum=format.integerBits?1:current===0?facts.minimumSubnormal:
      2**(Math.max(floorBinaryExponent(current),1-format.bias)-format.fractionBits);
    current+=quantum;
  }
  return values;
}

export function describeNumber(value) {
  if (Object.is(value, -0)) return '-0';
  if (!Number.isFinite(value)) return String(value);
  return Number.isInteger(value) && Math.abs(value) < 1e21 ? value.toLocaleString('en-US') : value.toPrecision(10);
}

export function exactDecimal(value) {
  if (!Number.isFinite(value)) return String(value);
  if (value === 0) return Object.is(value, -0) ? '-0' : '0';
  const storage = new DataView(new ArrayBuffer(8));
  storage.setFloat64(0, Math.abs(value), false);
  const bits = storage.getBigUint64(0, false);
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & ((1n << 52n) - 1n);
  const significand = exponent ? fraction | (1n << 52n) : fraction;
  const power = exponent ? exponent - 1023 - 52 : -1074;
  let text;
  if (power >= 0) text = (significand << BigInt(power)).toString();
  else {
    const places = -power;
    const digits = (significand * 5n ** BigInt(places)).toString().padStart(places + 1, '0');
    text = `${digits.slice(0, -places)}.${digits.slice(-places)}`.replace(/0+$/, '').replace(/\.$/, '');
  }
  return (value < 0 ? '-' : '') + text;
}

export function parseFormatInput(rawInput) {
  if (typeof rawInput === 'number') return rawInput;
  if (typeof rawInput !== 'string') throw new Error('Enter a numeric value');
  const trimmed = rawInput.trim();
  if (!trimmed) throw new Error('Enter a numeric value');
  const parsed = Number(trimmed);
  if (Number.isNaN(parsed) && trimmed.toLowerCase() !== 'nan') {
    throw new Error('Enter a valid numeric value or NaN');
  }
  return parsed;
}

export function inspectFormattedNumber(rawInput, format, flushing = false) {
  const value = parseFormatInput(rawInput);
  const facts = formatFacts(format);
  const rounded = roundFormat(value, format);
  const isSubnormal = !format.integerBits && Number.isFinite(rounded.value) &&
    rounded.value !== 0 && Math.abs(rounded.value) < facts.minimumNormal;
  let displayed = rounded;
  if (flushing && isSubnormal) {
    const negative = rounded.value < 0 || Object.is(rounded.value, -0);
    const signBit = 2 ** (format.exponentBits + format.fractionBits);
    displayed = {
      value: format.rule === 'fnuz' ? 0 : negative ? -0 : 0,
      bits: format.rule === 'fnuz' ? 0 : negative ? signBit : 0,
      status: 'flushed_to_zero',
    };
  }
  const binary = displayed.bits === null ? null : displayed.bits.toString(2).padStart(facts.bits, '0');
  const hex = displayed.bits === null ? null : displayed.bits.toString(16).padStart(Math.ceil(facts.bits / 4), '0');
  const plusOne = displayed.bits === null ?
    {value: NaN, bits: null, status: 'unrepresentable'} :
    roundFormat(displayed.value + 1, format);
  return {facts, rounded, displayed, flushed: Boolean(flushing && isSubnormal), binary, hex, plusOne};
}
