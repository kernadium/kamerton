import {shapes} from "./pixels.mjs";

export const defaults = Object.freeze({
  size: 96, shape: "deep", scale: 2, batch: 128, rate: .001, channels: 3, dtype: "fp32",
  width: 32, expansion: 16, depth: 4, bias: true, rmsEpsilon: 1e-6,
  optimizer: "adamw32", decay: 0, beta1: .9, beta2: .999, epsilon: 1e-8,
  initSeed: "291", sampleSeed: 271828,
});

function number(s, key, low, high, integer = false) {
  const v = s[key];
  if (typeof v !== "number" || !Number.isFinite(v) || Object.is(v, -0) || v < low || v > high ||
      (integer && !Number.isInteger(v))) {
    throw Error("Invalid " + key + ": expected " + (integer ? "an integer " : "a number ") +
      "from " + low + " to " + high + ".");
  }
}

function choice(s, key, values) {
  if (!values.includes(s[key])) throw Error("Invalid " + key + ": choose " + values.join(" or ") + ".");
}

export function checkSettings(s, gridPixels = null) {
  if (!s || typeof s !== "object" || Array.isArray(s) ||
      Object.keys(s).length !== Object.keys(defaults).length || !Object.keys(defaults).every(k => Object.hasOwn(s, k))) {
    throw Error("Invalid settings fields.");
  }
  choice(s, "shape", [...Object.keys(shapes), "custom"]);
  choice(s, "dtype", ["fp32", "bf16"]);
  choice(s, "optimizer", ["adamw32", "hybrid_blockwise_adamw8bit"]);
  choice(s, "channels", [1, 3]);
  number(s, "size", 16, 512, true);
  number(s, "scale", 1, 16, true);
  const pixelCount = gridPixels ?? s.size ** 2;
  number(s, "batch", 1, Math.min(256, pixelCount), true);
  number(s, "width", 1, 64, true);
  number(s, "expansion", 1, 128, true);
  number(s, "depth", 1, 4, true);
  choice(s, "bias", [true, false]);
  number(s, "rmsEpsilon", 1e-12, .1);
  number(s, "rate", 1e-6, .1);
  number(s, "decay", 0, 1);
  number(s, "epsilon", 1e-12, .1);
  for (const key of ["beta1", "beta2"]) {
    number(s, key, 0, 1);
    if (Math.fround(s[key]) >= 1) throw Error("Invalid " + key + ": must round below one in FP32.");
  }
  number(s, "sampleSeed", 0, 0xffffffff, true);
  if (typeof s.initSeed !== "string" || !/^(0|[1-9][0-9]{0,19})$/.test(s.initSeed) ||
      BigInt(s.initSeed) > 0xffffffffffffffffn) {
    throw Error("Invalid initSeed: expected unsigned 64-bit decimal.");
  }
  if (s.shape !== "custom") {
    const {model_width, intermediate_width, block_count} = shapes[s.shape];
    if (s.width !== model_width || s.expansion !== intermediate_width || s.depth !== block_count) {
      throw Error("Invalid shape: dimensions do not match the selected preset.");
    }
  }
}

export function optimizerConfiguration(s) {
  return {
    optimizer_variant: s.optimizer, variant_payload: {}, learning_rate: Math.fround(s.rate),
    weight_decay: Math.fround(s.decay), beta_one: Math.fround(s.beta1), beta_two: Math.fround(s.beta2),
    optimizer_epsilon: Math.fround(s.epsilon),
  };
}
