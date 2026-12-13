// Optimizer chapter of the training explainer video.
//
//   optimizerSteps(name, ctx[, opts])  name: 'adamw' | 'adam' | 'muon' | 'sgd' (or 'sgd_momentum')
//   raceSteps(ctx[, opts])
//
// Both return step objects in the player's scene contract:
//   { id, chapter, title, caption: { simple, expert }, tracks?, narration, camera: { x, y, w, h }, layers: ['optim'],
//     state(ctx), play(ctx) => Anime.js Timeline }
// ctx = { svg, layers, kit, trace, track, level, theme, reducedMotion }. state() is instant and idempotent.
// play() applies the previous step's state and returns a paused timeline whose last frame equals
// state(); after any state() call, earlier timelines are stale, so call play() again.
//
// Tracks: a step with "tracks" plays only in those tracks (data/explainer/storyboard.json is the source;
// the lists here are its copy). Guided (the default) uses full names instead of symbols, splits the
// dense step-size step in two and ends each chapter with a recap; Expert keeps symbols. "Previous step"
// always means the previous step of the same track. Captions come from data/explainer/narration.json
// when ctx.guide (or the Node copy) has it; the captions written here are the fallback.
//
// Placement (optional), from ctx.optim or opts: { origin: { x, y }, scale, chapter, raceChapter, layer }.
// The scenes are authored in a local 960 x 540 frame (the world extends to 1460 x 788). A local point
// p maps to origin + scale * p, and every camera is mapped the same way. The default scale, 1600/960,
// fills the player's default 1600 x 900 world.
import { buildModel } from './model.js';
import { el } from './scene.js';
import { fmt, sig, num } from './draw.js';
import { buildCast, adaptiveSpecs, sgdSpecs, castCameras, shortTitle, ADAPTIVE_PLANS, ADAM_SAME_PLAN, SGD_PLANS, ADAPTIVE_CAMS, SGD_CAMS } from './cast.js';
import { buildMuon, muonSpecs, muonDefs, MUON_PLANS, MUON_CAMS, MUON_CAMERAS, MUON_CAMERAS_GUIDED } from './muon.js';
import { buildRace, raceSpecs, raceDefs, RACE_PLANS, RACE_CAMS, RACE_CAMERAS, RACE_CAMERAS_GUIDED } from './race.js';
import { buildLearning, learningSpecs, learningDefs, LEARN_PLANS, LEARN_CAMS, LEARN_CAMERAS, LEARN_CAMERAS_GUIDED } from './learning.js';
import { trackOf, inTrack, guideOr, storySteps, storyTracks, storyFocus, captionsFor } from './guide.js';

export const OPTIMIZERS = [
  { id: 'adamw', label: 'AdamW', provenance: 'canonical-reference', note: 'the project’s optimizer', color: 'var(--viz-1)' },
  { id: 'adam', label: 'Adam', provenance: 'derived-comparison', note: 'educational comparison', color: 'var(--viz-5)' },
  { id: 'muon', label: 'Muon', provenance: 'canonical-reference', note: 'optional optimizer of the project (canonical muon_hybrid32)', color: 'var(--viz-3)' },
  { id: 'sgd', label: 'SGD with momentum', provenance: 'derived-comparison', note: 'educational comparison', color: 'var(--viz-6)' },
];
/** Narration group of each scene (the storyboard's video ids). */
export const GROUP = { adamw: 'optim.adamw', adam: 'optim.adam', sgd: 'optim.sgd', muon: 'optim.muon', race: 'optim.race', learning: 'learning' };

const runtimes = new WeakMap();
// One number per layer element, kept when its scenes are rebuilt: the scenes' SVG ids (clip paths, patterns)
// are then unique on the page and the same on every load and every rebuild.
const layerUids = new WeakMap();
let layerCount = 0;

function placement(ctx, opts = {}) {
  const o = { ...(ctx?.optim || {}), ...opts };
  return {
    ox: o.origin?.x ?? 0, oy: o.origin?.y ?? 0, k: o.scale ?? 1600 / 960,
    chapter: o.chapter ?? 'optimizer', raceChapter: o.raceChapter ?? o.chapter ?? 'optimizer',
    layerName: o.layer ?? 'optim',
  };
}
const toWorld = (P, c) => ({ x: P.ox + P.k * c.x, y: P.oy + P.k * c.y, w: P.k * c.w, h: P.k * c.h });

// One runtime per layer element and track: the root group, the model built from the trace, the scenes.
// The scenes' fixed labels depend on the track, so a track change rebuilds them.
function runtime(ctx, P, track) {
  const layer = ctx.layers?.[P.layerName] ?? ctx.layers?.scene ?? ctx.svg;
  if (!layer) throw new Error('optim: ctx has no svg or layer');
  let rt = runtimes.get(layer);
  if (!rt || !rt.root.isConnected || rt.trace !== ctx.trace || rt.track !== track) {
    rt?.root.remove();
    const root = el('g', { class: 'optim-root', 'data-optim-root': '', 'data-track': track, 'aria-hidden': 'true', transform: `translate(${P.ox} ${P.oy}) scale(${P.k})` }, layer);
    if (!layerUids.has(layer)) layerUids.set(layer, ++layerCount);
    rt = { root, uid: layerUids.get(layer), trace: ctx.trace, track, model: buildModel(ctx.trace), scenes: {} };
    runtimes.set(layer, rt);
  }
  return rt;
}
function scene(rt, kind) {
  if (!rt.scenes[kind]) {
    rt.scenes[kind] = kind === 'muon' ? buildMuon(rt.root, rt.model, rt.track) : kind === 'race' ? buildRace(rt.root, rt.model, rt.track, rt.uid)
      : kind === 'learning' ? buildLearning(rt.root, rt.trace, rt.track, rt.uid) : buildCast(rt.root, rt.model, kind, rt.track);
  }
  for (const [k, s] of Object.entries(rt.scenes)) s.S.g.style.display = k === kind ? '' : 'none';
  return rt.scenes[kind];
}
const SPECS = { adamw: adaptiveSpecs, adam: adaptiveSpecs, sgd: sgdSpecs, muon: muonSpecs, race: raceSpecs, learning: learningSpecs };
const PLANS = { adamw: ADAPTIVE_PLANS, adam: ADAPTIVE_PLANS, sgd: SGD_PLANS, muon: MUON_PLANS, race: RACE_PLANS, learning: LEARN_PLANS };
const planOf = (kind, d, track) => {
  const p = d.plan ?? PLANS[kind][d.spec] ?? [];
  return Array.isArray(p) ? p : (p[track] ?? p.expert ?? []);
};

// Build the step objects for one scene. `d.spec` names the cumulative spec the step ends on.
// cameraTable is { expert, guided }: Guided frames leave the bottom of the stage to the subtitles; the step's
// camera follows the player's track through ctx.trackNow() when the page provides it.
function steps(kind, defs, ctx, P, chapter, camNames, cameraTable) {
  const guide = guideOr(ctx?.guide);
  const group = GROUP[kind];
  const fromBoard = storyTracks(guide, group);
  // hold_ms in the storyboard: a key result (or a short line) to dwell on.
  const holds = Object.fromEntries((storySteps(guide, group) ?? []).filter((x) => x.hold_ms).map((x) => [x.id, x.hold_ms]));
  // The storyboard's focus (a CSS selector of what the step is about) wins over the scene's own.
  const focus = storyFocus(guide, group);
  const all = defs.map((d) => ({ ...d, tracks: fromBoard ? (fromBoard[d.id] ?? null) : (d.tracks ?? null) }))
    .filter((d) => !fromBoard || d.id in fromBoard);
  return all.map((d) => {
    const prevOf = (track) => { const seq = all.filter((x) => inTrack(x, track)); const i = seq.indexOf(d); return i > 0 ? seq[i - 1] : null; };
    let titleOverride = null;
    return {
      id: d.id,
      chapter,
      get title() {
        if (titleOverride !== null) return titleOverride;
        if (typeof d.title === 'string') return d.title;
        const tr = (ctx?.trackNow?.() ?? 'guided') === 'expert' ? 'expert' : 'guided';
        return d.title?.[tr] ?? d.title?.guided ?? d.title?.expert ?? '';
      },
      set title(v) { titleOverride = v; },
      caption: captionsFor(guide ? { ...guide, trace: guide.trace ?? ctx?.trace } : null, group, d.id) ?? d.caption,
      narration: group,
      ...(d.tracks ? { tracks: d.tracks } : {}),
      ...((holds[d.id] ?? d.hold) ? { hold: holds[d.id] ?? d.hold } : {}),
      ...((focus[d.id] ?? d.focus) ? { focus: focus[d.id] ?? d.focus } : {}),
      cameras: { expert: toWorld(P, cameraTable.expert[camNames[d.spec]]), guided: toWorld(P, cameraTable.guided[camNames[d.spec]]) },
      get camera() { return this.cameras[(ctx?.trackNow?.() ?? 'guided') === 'expert' ? 'expert' : 'guided']; },
      layers: [P.layerName],
      state(c = ctx) {
        const tr = trackOf(c);
        const rt = runtime(c, P, tr);
        const sc = scene(rt, kind);
        sc.S.apply(SPECS[kind](sc, tr)[d.spec]);
      },
      play(c = ctx) {
        const tr = trackOf(c);
        const rt = runtime(c, P, tr);
        const sc = scene(rt, kind);
        const sp = SPECS[kind](sc, tr);
        const prev = prevOf(tr);
        const A = prev ? sp[prev.spec] : {};
        sc.S.apply(A);
        const tl = sc.S.timeline(A, sp[d.spec], planOf(kind, d, tr));
        // A scene may add presentation frames of its own (step counter, timed pacing beats).
        sc.extra?.(tl, prev ? prev.spec : null, d.spec, tr, c);
        if (c.reducedMotion) { tl.seek(tl.duration); sc.S.apply(sp[d.spec]); }
        return tl;
      },
    };
  });
}

// ---------- captions (fallback when narration.json is not available; every number read from the trace) ----------
const n4 = (v) => fmt(v, 4);
const GU = ['guided'], EX = ['expert'];
function adamwDefs(m) {
  const a = m.adamw, [r1, r2, r3] = a.rows, H = m.hyper;
  const dm = a.decayMultiplier;
  return [
    { id: 'adamw-gradient', title: 'The gradient arrives', spec: 'gradient', caption: {
      simple: `Training step ${a.step}. The backward pass has just produced a gradient for every weight. We follow three real weights of the tiny network: ${n4(r1.g)}, ${n4(r2.g)} and ${n4(r3.g)}.`,
      expert: `Step k = ${a.step} of the reference run (adamw32, one apply_step call): ${r1.name} ${r1.sym} (g = ${n4(r1.g)}), ${r2.name} ${r2.sym} (g = ${n4(r2.g)}) and ${r3.name} ${r3.sym} (g = ${n4(r3.g)}).` } },
    { id: 'adamw-moments', title: 'Two memories per weight', spec: 'moments', caption: {
      simple: `AdamW keeps two memories for every weight: the momentum and the average of squared gradients. For the first weight: ${sig(r1.m, 5)} and ${sig(r1.v, 5)}.`,
      expert: `m ← β₁m + (1 − β₁)g and v ← β₂v + (1 − β₂)g² with β₁ = ${num(H.beta1)}, β₂ = ${num(H.beta2)}, from m = v = 0. For ${r1.sym}: m = ${sig(r1.m, 5)}, v = ${sig(r1.v, 5)}.` } },
    { id: 'adamw-bias-correction', title: { guided: 'Start-up correction', expert: 'Bias correction' }, spec: 'bias', caption: {
      simple: `Both memories started at zero, so AdamW scales them back up: it divides by ${sig(a.c1, 3)} and ${sig(a.c2, 3)}.`,
      expert: `m̂ = m/c₁ and v̂ = v/c₂ with c₁ = ${sig(a.c1, 9)}, c₂ = ${sig(a.c2, 9)}. For ${r1.sym}: m̂ = ${sig(r1.mh, 5)}, v̂ = ${sig(r1.vh, 5)}.` } },
    { id: 'g-adamw-ratio', title: 'Dividing momentum by typical size', spec: 'ratio', tracks: GU, caption: {
      simple: `Divide the momentum by the typical gradient size: the gradient’s sign, size about 1 (${fmt(r1.dir, 4)}, ${fmt(r2.dir, 4)} and ${fmt(r3.dir, 4)}).`,
      expert: `m̂ / (√v̂ + ε) = ${fmt(r1.dir, 7)}, ${fmt(r2.dir, 7)}, ${fmt(r3.dir, 7)}.` } },
    { id: 'adamw-step-size', title: 'Why each step is close to the learning rate in size', spec: 'step', caption: {
      simple: `Every weight moves by about the learning rate: ${sig(Math.abs(r1.delta), 3)}, ${sig(Math.abs(r2.delta), 3)} and ${sig(Math.abs(r3.delta), 3)}.`,
      expert: `Δ = η·m̂/(√v̂ + ε) with η = ${num(H.lr)}, ε = ${num(H.eps)}: ratio ${fmt(r1.dir, 7)}, ${fmt(r2.dir, 7)}, ${fmt(r3.dir, 7)} ≈ sign(g), since |g| ≫ ε; decay adds its own displacement.` } },
    { id: 'adamw-decay', title: { guided: 'Weight decay', expert: 'Decoupled weight decay' }, spec: 'decay', caption: {
      simple: `Weight decay pulls each weight towards zero first: ×${num(dm)}, ${fmt(r2.w, 5)} becomes ${fmt(r2.dec, 5)}.`,
      expert: `w ← fl32(w·fl32(1 − ηλ)) = w·${num(dm)} (λ = ${num(H.wd)}). ${r2.sym}: ${fmt(r2.w, 7)} → ${fmt(r2.dec, 7)} → ${fmt(r2.wn, 7)}.` } },
    { id: 'adamw-exemptions', title: { guided: 'What is not shrunk', expert: 'What is not decayed' }, spec: 'exempt', caption: {
      simple: `The output bias is never shrunk: it moves only by its step, from ${n4(r3.w)} to ${n4(r3.wn)}.`,
      expert: `The decay multiplier is 1 for the output-projection bias and ${num(dm)} for every other trainable tensor.` } },
    { id: 'adamw-new-weights', title: 'The new weights', spec: 'new', caption: {
      simple: `The new weights: ${n4(r1.wn)}, ${n4(r2.wn)}, ${n4(r3.wn)}. The loss falls from ${n4(a.loss)} to ${n4(a.lossNext)}.`,
      expert: `w′ = fl32(w·decay − fl32(η·direction)): ${fmt(r1.wn, 7)}, ${fmt(r2.wn, 7)}, ${fmt(r3.wn, 7)}. Loss after this step: ${fmt(a.lossNext, 6)}.` } },
    { id: 'g-adamw-recap', title: 'So far: one full turn of the loop', spec: 'recap', tracks: GU, caption: {
      simple: `One full turn of the loop: forward, loss, blame backwards, and a small step for every weight.`,
      expert: `One full training step: forward, loss, backward, update.` } },
    { id: 'g-toy', title: 'One step on two made-up evenings', spec: 'toy', tracks: GU, caption: {
      simple: 'One step on two made-up evenings shows how learning works, not how to predict real taste; an update does not have to make every score better.',
      expert: 'One toy step on two fictional evenings: the mechanics of learning, with no guaranteed improvement.' } },
  ];
}

function adamDefs(m) {
  const a = m.adam, aw = m.adamw, [r1, r2, r3] = a.rows;
  const w2 = aw.rows[1];
  const tag = 'An educational comparison, not one of our engines’ optimizers. ';
  return [
    { id: 'adam-same', title: 'Adam: AdamW without decay', spec: 'gradient', caption: {
      simple: `${tag}Plain Adam is our AdamW arithmetic with weight decay switched off, and sees the same gradients: ${n4(r1.g)}, ${n4(r2.g)} and ${n4(r3.g)}.`,
      expert: `${tag}${a.definition}` } },
    { id: 'adam-memories', title: 'Same memories, same step', spec: 'step', plan: ADAM_SAME_PLAN, caption: {
      simple: `Same memories, same correction, same ratio (the gradient’s sign, size about 1): steps of ${sig(Math.abs(r1.delta), 3)}, ${sig(Math.abs(r2.delta), 3)} and ${sig(Math.abs(r3.delta), 3)}.`,
      expert: `m, v, m̂, v̂ and m̂/(√v̂ + ε) are bit-for-bit AdamW’s at this step: ${fmt(r1.dir, 7)}, ${fmt(r2.dir, 7)}, ${fmt(r3.dir, 7)}.` } },
    { id: 'adam-one-difference', title: 'The one difference', spec: 'decay', caption: {
      simple: `No weight decay: AdamW would first pull ${r2.sym} from ${fmt(w2.w, 5)} to ${fmt(w2.dec, 5)}; Adam does not.`,
      expert: `Weight decay 0, so the decay multiplier is ${num(r2.decMult)} and decayed_parameter = parameter_before.` } },
    { id: 'adam-new-weights', title: 'Adam’s new weights', spec: 'new', caption: {
      simple: `Adam’s new weights: ${n4(r1.wn)}, ${n4(r2.wn)} and ${n4(r3.wn)}. The rings mark AdamW’s.`,
      expert: `Adam after one step: ${fmt(r1.wn, 7)}, ${fmt(r2.wn, 7)}, ${fmt(r3.wn, 7)}; AdamW: ${fmt(aw.rows[0].wn, 7)}, ${fmt(w2.wn, 7)}, ${fmt(aw.rows[2].wn, 7)}.` } },
    { id: 'g-adam-recap', title: 'So far: Adam', spec: 'recap', tracks: GU, caption: {
      simple: `Adam is AdamW without the pull towards zero.`, expert: `Adam: AdamW with weight decay 0.` } },
  ];
}

function sgdDefs(m) {
  const s = m.sgd, [r1, r2, r3] = s.rows;
  const aw = m.adamw;
  const tag = 'An educational comparison, not one of our engines’ optimizers. ';
  return [
    { id: 'sgd-gradient', title: 'SGD with momentum', spec: 'gradient', caption: {
      simple: `${tag}It starts from the same weights and sees the same first gradients: ${n4(r1.g)}, ${n4(r2.g)}, ${n4(r3.g)}.`,
      expert: `${tag}${s.definition} Learning rate ${num(s.lr)}, momentum μ = ${num(s.momentum)}.` } },
    { id: 'sgd-momentum', title: { guided: 'One memory: the momentum', expert: 'One memory: the momentum buffer' }, spec: 'momentum', caption: {
      simple: `One memory per weight, a running sum of gradients; at the first step it is the gradient.`,
      expert: `b₁ = g₁ (no dampening): ${sig(r1.b, 5)}, ${sig(r2.b, 5)}, ${sig(r3.b, 5)}.` } },
    { id: 'sgd-step', title: 'Steps as uneven as the gradients', spec: 'step', caption: {
      simple: `The step is the learning rate times the buffer: ${sig(Math.abs(r1.delta), 3)}, ${sig(Math.abs(r2.delta), 3)} and ${sig(Math.abs(r3.delta), 3)}.`,
      expert: `Δ = fl32(η·b); AdamW’s steps (thin arrows): ${sig(Math.abs(aw.rows[0].delta), 3)}, ${sig(Math.abs(aw.rows[1].delta), 3)}, ${sig(Math.abs(aw.rows[2].delta), 3)}.` } },
    { id: 'sgd-new-weights', title: 'SGD’s new weights', spec: 'new', caption: {
      simple: `SGD’s new weights: ${n4(r1.wn)}, ${n4(r2.wn)} and ${n4(r3.wn)}; the loss falls from ${n4(s.loss)} to ${n4(s.lossNext)}.`,
      expert: `w′ = w − fl32(ηb): ${fmt(r1.wn, 7)}, ${fmt(r2.wn, 7)}, ${fmt(r3.wn, 7)}. Loss after this step: ${fmt(s.lossNext, 6)}.` } },
    { id: 'g-sgd-recap', title: 'So far: SGD with momentum', spec: 'recap', tracks: GU, caption: {
      simple: `SGD with momentum steps in proportion to each gradient.`, expert: `SGD: Δ ∝ g.` } },
  ];
}

export function optimizerSteps(name, ctx, opts = {}) {
  const P = placement(ctx, opts);
  const model = buildModel(ctx.trace);
  const id = name === 'sgd_momentum' ? 'sgd' : name;
  const cast = { expert: castCameras('expert'), guided: castCameras('guided') };
  if (id === 'adamw') return steps('adamw', adamwDefs(model), ctx, P, P.chapter, ADAPTIVE_CAMS, cast);
  if (id === 'adam') return steps('adam', adamDefs(model), ctx, P, P.chapter, ADAPTIVE_CAMS, cast);
  if (id === 'sgd') return steps('sgd', sgdDefs(model), ctx, P, P.chapter, SGD_CAMS, cast);
  if (id === 'muon') return steps('muon', muonDefs(model), ctx, P, P.chapter, MUON_CAMS, { expert: MUON_CAMERAS, guided: MUON_CAMERAS_GUIDED });
  throw new Error(`optim: unknown optimizer ${name}`);
}

/** The learning chapter ("It learns the rule by itself"), after the race: its own layer, to the right of the race. */
export function learningSteps(ctx, opts = {}) {
  const P = placement(ctx, { origin: { x: 2000, y: 1120 }, layer: 'learn', chapter: 'learning', raceChapter: 'learning', ...opts });
  return steps('learning', learningDefs(ctx.trace), ctx, P, 'learning', LEARN_CAMS, { expert: LEARN_CAMERAS, guided: LEARN_CAMERAS_GUIDED });
}

export function raceSteps(ctx, opts = {}) {
  const P = placement(ctx, opts);
  const model = buildModel(ctx.trace);
  return steps('race', raceDefs(model), ctx, P, P.raceChapter, RACE_CAMS, { expert: RACE_CAMERAS, guided: RACE_CAMERAS_GUIDED });
}

export { shortTitle };
