// Explainer data accessor for data/explainer/trace.json and data/explainer/storyboard.json.
//
// No maths lives here. Every number the explainer shows is read from trace.json, which
// gen/explainer_trace.py computes with the canonical reference implementation (comparison
// optimizers are labelled "derived-comparison" there). This module only:
//   - resolves JSON Pointers (RFC 6901) into the trace,
//   - fills caption placeholders {{/json/pointer|decimals}} with trace numbers,
//   - switches /inference/fp32 and /training/fp32 pointers to bf16 for a precision toggle
//     (explicit bf16 pointers are never rewritten; steps with fixed_mode: true are never switched),
//   - lists a video's steps in order.
// Tweened frames between two recorded values are presentation only; never label them as states.

const PLACEHOLDER = /\{\{\s*(\/[^|}]*?)\s*(?:\|\s*(\d+)\s*)?\}\}/g;
const MINUS = "−";

export function resolvePointer(document, pointer) {
  if (pointer === "") return document;
  if (typeof pointer !== "string" || !pointer.startsWith("/")) {
    throw new Error(`not a JSON pointer: ${pointer}`);
  }
  let current = document;
  for (const raw of pointer.slice(1).split("/")) {
    const token = raw.replaceAll("~1", "/").replaceAll("~0", "~");
    if (Array.isArray(current)) {
      if (!/^(0|[1-9][0-9]*)$/.test(token) || Number(token) >= current.length) {
        throw new Error(`${pointer}: bad index ${token}`);
      }
      current = current[Number(token)];
    } else if (current !== null && typeof current === "object") {
      if (!Object.hasOwn(current, token)) throw new Error(`${pointer}: missing member ${token}`);
      current = current[token];
    } else {
      throw new Error(`${pointer}: cannot descend into a scalar at ${token}`);
    }
  }
  return current;
}

// Presentation formatting only: fixed decimals and a typographic minus sign.
export function formatNumber(value, decimals = 3) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`not a finite number: ${value}`);
  }
  const text = value.toFixed(decimals);
  return text.startsWith("-") ? MINUS + text.slice(1) : text;
}

// Precision toggle: storyboard pointers name fp32; bf16 swaps that one segment. Explicit bf16
// pointers and optimizer runs (fp32 only) are left alone.
export function withMode(pointer, mode) {
  if (mode !== "fp32" && mode !== "bf16") throw new Error(`unknown mode ${mode}`);
  return mode === "bf16" ? pointer.replace(/^\/(inference|training)\/fp32\//, "/$1/bf16/") : pointer;
}

export function renderCaption(text, trace, { mode = "fp32" } = {}) {
  return text.replace(PLACEHOLDER, (_, pointer, decimals) =>
    formatNumber(resolvePointer(trace, withMode(pointer, mode)), decimals === undefined ? 3 : Number(decimals)));
}

// A step's caption at one level; steps marked fixed_mode compare both precisions and never switch.
export function renderStepCaption(step, level, trace, { mode = "fp32" } = {}) {
  return renderCaption(step.caption[level], trace, { mode: step.fixed_mode ? "fp32" : mode });
}

// Steps of one video, in order, each with its chapter id and title.
export function videoSteps(storyboard, videoId) {
  const video = storyboard.videos[videoId];
  if (!video) throw new Error(`unknown video ${videoId}`);
  return video.chapters.flatMap((chapter) =>
    chapter.steps.map((step) => ({ chapterId: chapter.id, chapterTitle: chapter.title, ...step })));
}

export async function loadExplainer(ctx) {
  if (ctx?.data) {
    const [trace, storyboard] = await Promise.all([
      ctx.data('explainer-trace'),
      ctx.data('explainer-storyboard'),
    ]);
    return { trace, storyboard };
  }
  const bundled = globalThis.KAMERTON?.data;
  if (bundled && 'explainer-trace' in bundled && 'explainer-storyboard' in bundled) {
    return { trace: bundled['explainer-trace'], storyboard: bundled['explainer-storyboard'] };
  }
  throw new Error('explainer data is not bundled with this page');
}
