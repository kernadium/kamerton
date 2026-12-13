// "From a seed and an address to a weight": the generator's pipeline with the live values of one
// starting weight, computed by the exact generator (spec-rng-core.js). A stepper walks the stages;
// selecting a weight in the demo below (event "spec-rng:select") re-traces it here.
import { ensureStyle, svgEl, htmlEl, node, edge, defineRoles, stepper, flow, hoverLayer } from './nn-common.js';
import { normalAt, parameterRegistry, TINY, hex32, hex64, normalStream } from './spec-rng-core.js';

const ROLE_OF = ['act', 'w', 'w', 'mix', 'grad', 'opt', 'loss'];
const STEP_NAMES = ['Seed and address', 'Counter block', 'Philox, ten rounds', 'Random words', 'Uniform numbers', 'Bell-curve value', 'Starting weight'];
const ROLE_LABEL = {
  input_projection: 'input-projection weights', up_projection: 'up-projection weights', gate_projection: 'gate-projection weights',
  down_projection: 'down-projection weights', output_projection: 'output-projection weights',
};
const h8 = (n) => (n >>> 0).toString(16).padStart(8, '0');
const num = (x, d = 8) => (x < 0 ? '−' : '') + Math.abs(x).toPrecision(d);

function traceOf(seed, param, element) {
  const r = normalAt(seed, param.ordinal, element, true);
  const a = r.attempts[r.attempts.length - 1];
  const weight = Math.fround(r.z * param.scale);
  const stream = normalStream(param.ordinal, a.attempt);
  return { seed, param, element, r, a, weight, stream, rejected: r.attempts.length - 1 };
}

export default function mount(stage, ctx = {}) {
  ensureStyle();
  const reduced = Boolean(ctx.reducedMotion) || matchMedia('(prefers-reduced-motion: reduce)').matches;
  const params = parameterRegistry(TINY).filter((p) => p.kind === 'matrix');
  let t = traceOf(0x123n, params.find((p) => p.role === 'up_projection'), 0);
  let level = ctx.level || 'simple';

  stage.classList.add('nnf', 'sf');
  const head = htmlEl('div', { class: 'sf-head' },
    htmlEl('p', { class: 'sf-title', text: 'From a seed and an address to a starting weight' }),
    htmlEl('span', { class: 'sf-tag', 'data-k': 'which' }));
  const wrap = htmlEl('div', { style: 'position:relative' });
  const detail = htmlEl('div', { class: 'nnf-detail', 'aria-live': 'polite' });
  stage.append(head, wrap, detail);

  let nodes = [], edges = [], stopFlow = () => {}, current = 0, layout = '';
  const fmtNodes = () => {
    const { a, r, param } = t;
    const [e0, e1] = [Number(BigInt(t.element) & 0xffffffffn), Number(BigInt(t.element) >> 32n)];
    const s = t.stream;
    return [
      { title: 'Seed and address', lines: [hex64(t.seed), `matrix ${param.ordinal} · element ${t.element}`], sub: `attempt ${a.attempt}` },
      { title: 'Counter block', lines: [`${h8(e0)} ${h8(e1)}`, `${h8(Number(s & 0xffffffffn))} ${h8(Number(s >> 32n))}`], sub: 'position · stream' },
      { title: 'Philox4x32-10', lines: ['10 rounds', 'multiply · mix · key'], sub: 'whole numbers only' },
      { title: 'Random words', lines: [`${h8(a.w1)}`, `${h8(a.w2)}`], sub: `lanes ${a.lane} and ${a.lane + 1}` },
      { title: 'Uniform pair', lines: [num(a.first), num(a.second)], sub: 'top 24 bits ÷ 2²⁴' },
      { title: 'Bell-curve value', lines: [num(r.z)], sub: t.rejected ? `${t.rejected} pair${t.rejected > 1 ? 's' : ''} rejected first` : 'inside the circle' },
      { title: 'Starting weight', lines: [num(t.weight)], sub: `× ${num(param.scale)}` },
    ];
  };

  function render() {
    const narrow = wrap.getBoundingClientRect().width < 560;
    layout = narrow ? 'narrow' : 'wide';
    stopFlow();
    wrap.textContent = '';
    const data = fmtNodes();
    const W = narrow ? 340 : 820, NW = narrow ? 300 : 184, NH = 104;
    const pos = narrow
      ? data.map((_, i) => ({ x: 20, y: 8 + i * (NH + 26) }))
      : data.map((_, i) => (i < 4 ? { x: i * 212, y: 8 } : { x: 106 + (i - 4) * 212, y: 192 }));
    const H = narrow ? 8 + 7 * NH + 6 * 26 + 8 : 192 + NH + 8;
    const svg = svgEl('svg', { class: 'nnf-svg sf-svg', viewBox: `0 0 ${W} ${H}`, role: 'img',
      'aria-label': `Pipeline: seed ${hex64(t.seed)} and address (matrix ${t.param.ordinal}, element ${t.element}) become counter words, Philox output words ${h8(t.a.w1)} and ${h8(t.a.w2)}, uniform numbers ${num(t.a.first)} and ${num(t.a.second)}, the bell-curve value ${num(t.r.z)} and the starting weight ${num(t.weight)}.` });
    const fills = defineRoles(svg, ['act', 'w', 'mix', 'grad', 'opt', 'loss']);
    const edgeLayer = svgEl('g', {}, svg), flowLayer = svgEl('g', {}, svg), nodeLayer = svgEl('g', {}, svg);
    edges = [];
    for (let i = 0; i < 6; i++) {
      const A = pos[i], B = pos[i + 1];
      let d;
      if (narrow) d = `M${A.x + NW / 2},${A.y + NH} C${A.x + NW / 2},${A.y + NH + 14} ${B.x + NW / 2},${B.y - 14} ${B.x + NW / 2},${B.y - 2}`;
      else if (i === 3) d = `M${A.x + NW / 2},${A.y + NH} C${A.x + NW / 2},${A.y + NH + 70} ${B.x + NW / 2},${B.y - 70} ${B.x + NW / 2},${B.y - 2}`;
      else d = `M${A.x + NW},${A.y + NH / 2} C${A.x + NW + 16},${A.y + NH / 2} ${B.x - 16},${B.y + NH / 2} ${B.x - 2},${B.y + NH / 2}`;
      edges.push(edge(edgeLayer, d, ROLE_OF[i + 1]));
    }
    nodes = data.map((n, i) => node(nodeLayer, { x: pos[i].x, y: pos[i].y, w: NW, h: NH, role: ROLE_OF[i], title: n.title, lines: n.lines, sub: n.sub, fills,
      label: `${n.title}: ${n.lines.join(', ')}. ${n.sub}`, tip: `${n.title}\n${n.lines.join('\n')}\n${n.sub}` }));
    wrap.append(svg);
    hoverLayer(wrap, svg, nodes);
    nodes.forEach((n, i) => n.g.addEventListener('click', () => { st.stop(); st.go(i); }));
    stopFlow = flow(flowLayer, edges.map((e, i) => ({ path: e.path, role: ROLE_OF[i + 1] })), { reducedMotion: reduced, duration: 2200, count: 1 });
    highlight(current);
  }

  function highlight(i) {
    current = i;
    nodes.forEach((n, k) => { n.g.classList.toggle('is-active', k === i); n.g.classList.toggle('is-later', k > i); });
    edges.forEach((e, k) => e.g.classList.toggle('is-active', k === i - 1));
    detail.innerHTML = explain(i);
  }

  function explain(i) {
    const { a, r, param, seed, element, weight, stream } = t;
    const role = ROLE_LABEL[param.role] || param.name;
    const S = level === 'expert';
    const rej = t.rejected ? (S ? ` Attempts 0–${t.rejected - 1} landed outside the unit disk and were rejected; attempt ${a.attempt} is shown.` : ` The first ${t.rejected === 1 ? 'pair' : t.rejected + ' pairs'} fell outside the circle and ${t.rejected === 1 ? 'was' : 'were'} skipped; the attempt shown is number ${a.attempt + 1}.`) : '';
    const x = [
      S ? `<strong>Address.</strong> key = seed = <code>${hex64(seed)}</code>; random-matrix ordinal ${param.ordinal} (${param.name}); element index ${element} (row-major); sampler attempt ${a.attempt}.`
        : `<strong>Seed and address.</strong> The seed <code>${hex64(seed)}</code> chooses the whole set of starting weights. The address chooses one number: entry ${element} of the ${role}, which the generator knows as random matrix number ${param.ordinal}.`,
      S ? `<strong>Counter.</strong> stream = 0x1800000000000000 + ${param.ordinal} × 128 + ⌊${a.attempt}/2⌋ = <code>${hex64(stream)}</code>; counter words (element low, element high, stream low, stream high), key words (seed low, seed high).`
        : `<strong>Counter block.</strong> The address becomes four 32-bit numbers: two for the weight's position and two for its stream, <code>${hex64(stream)}</code>. Every matrix owns its own block of 128 streams, so no two draws ever share a counter.`,
      S ? `<strong>Philox4x32-10.</strong> Each round: (c₀, c₁, c₂, c₃) ← (hi(M₁c₂) ⊕ c₁ ⊕ k₀, lo(M₁c₂), hi(M₀c₀) ⊕ c₃ ⊕ k₁, lo(M₀c₀)) with M₀ = 0xD2511F53, M₁ = 0xCD9E8D57; then k₀ += 0x9E3779B9, k₁ += 0xBB67AE85 (mod 2³²) after rounds one to nine.`
        : `<strong>Philox, ten rounds.</strong> Ten rounds of multiplying by two fixed constants, swapping halves and mixing in the seed scramble the counter so thoroughly that neighbouring addresses give unrelated bits. Only whole-number arithmetic is used, so every language gets exactly the same bits.`,
      S ? `<strong>Words.</strong> Attempt ${a.attempt} reads lanes ${a.lane} and ${a.lane + 1}: <code>0x${h8(a.w1)}</code>, <code>0x${h8(a.w2)}</code>. Attempts 2j and 2j+1 share one block (lanes 0–1, then 2–3); the next pair moves to the next stream.`
        : `<strong>Random words.</strong> The result is four 32-bit words. This attempt uses the pair <code>0x${h8(a.w1)}</code> and <code>0x${h8(a.w2)}</code>; a retry would use the other two, then move on to the next stream.`,
      S ? `<strong>full24.</strong> u = round32((w ≫ 8) · 2⁻²⁴): u₁ = ${num(a.first)}, u₂ = ${num(a.second)} (exact binary32). Then v = round32(round32(2u) − 1): v₁ = ${num(a.v1)}, v₂ = ${num(a.v2)}.`
        : `<strong>Uniform numbers.</strong> Each word keeps its top 24 bits, divided by 16,777,216: a number from 0 up to, but not including, 1, which FP32 stores exactly: ${num(a.first)} and ${num(a.second)}.`,
      S ? `<strong>Polar method.</strong> s = round32(v₁² + v₂²) = ${num(a.s)} &lt; 1, accepted.${rej} z = round32(v₁ · sqrt32(div32(round32(−2 · log32 s), s))): log s = ${num(a.logS)}, quotient ${num(a.quotient)}, multiplier ${num(a.multiplier)}, z = ${num(r.z)} (<code>0x${hex32(r.z)}</code>), with correctly rounded log32, div32 and sqrt32.`
        : `<strong>Bell-curve value.</strong> Stretched to the range from −1 to 1, the two numbers are a point in a square. It lands inside the circle of radius 1 (its squared distance from the centre is ${num(a.s, 4)}), so the polar formula turns it into a bell-curve value: ${num(r.z)}.${rej}`,
      S ? `<strong>Weight.</strong> w = round32(z · s<sub>role</sub>) with s = round32(1/√fan-in)${param.depth ? ' · round32(1/√K)' : ''} = ${num(param.scale)} (<code>0x${hex32(param.scale)}</code>): w = ${num(weight)} (<code>0x${hex32(weight)}</code>).`
        : `<strong>Starting weight.</strong> The value is shrunk to suit the layer: these weights each see ${param.fanIn} inputs, so the scale is 1 divided by the square root of ${param.fanIn}, ${num(param.scale)}. ${num(r.z)} × ${num(param.scale)} = ${num(weight)}: the number every engine starts from.`,
    ];
    return x[i];
  }

  stage.querySelector('[data-k=which]').textContent = `Live: computed in your browser`;
  render();
  const st = stepper(stage, { steps: STEP_NAMES, onStep: highlight, reducedMotion: reduced, interval: 3000, autoplay: false, after: wrap });
  highlight(st.index);

  ctx.onLevelChange?.((l) => { level = l; highlight(current); });
  document.addEventListener('spec-rng:select', (e) => {
    const { seed, role, element } = e.detail || {};
    const p = params.find((q) => q.role === role);
    if (!p) return;
    try { t = traceOf(seed, p, element); } catch { return; }
    const keep = current;
    render();
    highlight(keep);
  });
  let lastW = 0;
  new ResizeObserver(([en]) => {
    const w = en.contentRect.width;
    if (Math.abs(w - lastW) < 2) return;
    lastW = w;
    const want = w < 560 ? 'narrow' : 'wide';
    if (want !== layout) requestAnimationFrame(() => { const keep = current; render(); highlight(keep); });
  }).observe(wrap);
}
