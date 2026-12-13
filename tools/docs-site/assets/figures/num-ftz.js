// Flush to zero: every value a type stores just above zero, drawn to scale, and the same line when the
// hardware replaces the thin end (subnormals) with zero. Values from num-core.js.
import * as core from './num-core.js';
import { el, grouped, segmented } from './num-ui.js';

const NS = 'http://www.w3.org/2000/svg';
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const pow2 = (k) => `2${String(k).split('').map((c) => SUP[c]).join('')}`;

export default function mount(stage, ctx = {}) {
  const d3 = window.d3;
  let level = ctx.level || 'simple';
  let key = 'e4m3fn';
  stage.classList.add('nf', 'nf-ftz');
  const uid = `nz${Math.random().toString(36).slice(2, 7)}`;
  const ctl = segmented('Data type', [{ value: 'e4m3fn', label: 'FP8 E4M3FN' }, { value: 'bf16', label: 'BF16 (our network)' }], () => key, (v) => { key = v; draw(); });
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('role', 'img');
  const note = el('p', { class: 'nf-note' });
  stage.append(ctl.group, svg, note);

  const show = (v) => {
    const p = core.plain(v, 5);
    return p.zeros > 6 ? `0.000…${p.digits} (${p.zeros} zeros after the point)` : p.text;
  };

  function draw() {
    const f = core.FORMATS[key];
    const W = Math.max(300, stage.clientWidth);
    const H = 206;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('height', H);
    const nor = core.smallestNormal(f);
    const sub = core.smallestSubnormal(f);
    const end = 2 * nor; // zero, the thin end, and the first stretch of full-precision numbers (same spacing)
    const x = d3.scaleLinear().domain([0, end]).range([12, W - 12]);
    const count = Math.round(end / sub);
    const values = d3.range(0, count + 1).map((k) => k * sub);
    const nSub = Math.round(nor / sub) - 1;
    const dense = count > W / 3;
    const s = d3.select(svg);
    s.selectAll('*').remove();
    const defs = s.append('defs');
    defs.append('marker').attr('id', `${uid}-ah`).attr('viewBox', '0 0 10 10').attr('refX', 8).attr('refY', 5).attr('markerWidth', 7).attr('markerHeight', 7)
      .attr('orient', 'auto-start-reverse').append('path').attr('class', 'nf-arrowhead').attr('d', 'M1 1 L9 5 L1 9 z');
    const lane = (y, label, keepSub) => {
      s.append('text').attr('class', 'nf-lane-label').attr('x', 12).attr('y', y - (keepSub ? 50 : 28)).text(label);
      s.append('line').attr('class', 'nf-baseline').attr('x1', x(0)).attr('x2', x(end)).attr('y1', y + 10).attr('y2', y + 10);
      const kept = values.filter((v) => v === 0 || v >= nor || keepSub);
      if (dense) {
        if (keepSub) s.append('rect').attr('class', 'nf-band').attr('x', x(sub)).attr('y', y - 8).attr('width', x(nor) - x(sub)).attr('height', 18).attr('opacity', 0.45);
        s.append('rect').attr('class', 'nf-band').attr('x', x(nor)).attr('y', y - 8).attr('width', x(end) - x(nor)).attr('height', 18);
      } else {
        s.selectAll(null).data(kept.filter((v) => v > 0)).join('line').attr('class', (v) => (v < nor ? 'nf-tick is-sub' : 'nf-tick'))
          .attr('x1', (v) => x(v)).attr('x2', (v) => x(v)).attr('y1', y - 8).attr('y2', y + 10);
      }
      s.append('circle').attr('class', keepSub ? 'nf-band' : 'nf-zero').attr('cx', x(0)).attr('cy', y + 1).attr('r', 4.5);
    };
    lane(76, level === 'expert' ? 'Subnormals kept (gradual underflow)' : 'Stored as usual', true);
    // bracket over the thin end
    const by = 52;
    s.append('path').attr('class', 'nf-bracket').attr('d', `M${x(sub)} ${by + 6} V${by} H${x(nor) - 4} V${by + 6}`);
    s.append('text').attr('class', 'nf-bracket-text').attr('x', (x(sub) + x(nor)) / 2).attr('y', by - 4).attr('text-anchor', 'middle')
      .text(level === 'expert' ? `${grouped(nSub)} subnormals` : `thin end: ${grouped(nSub)} tiny numbers`);
    lane(152, level === 'expert' ? 'Flush to zero (FTZ): subnormal results become ±0' : 'With flush to zero', false);
    // the flushed stretch, and one arrow back to zero
    const gy = 152;
    s.append('rect').attr('class', 'nf-gap').attr('x', x(sub) - 3).attr('y', gy - 12).attr('width', x(nor) - x(sub)).attr('height', 26).attr('rx', 6);
    s.append('path').attr('class', 'nf-arrow').attr('marker-end', `url(#${uid}-ah)`).attr("d", `M${x(nor) - 12} ${gy + 6} H${x(0) + 10}`);
    const gapW = x(nor) - x(sub);
    if (gapW > 180) s.append('text').attr('class', 'nf-gap-text').attr('x', (x(sub) + x(nor)) / 2).attr('y', gy - 3).attr('text-anchor', 'middle').text('all of these become 0');
    const ax = (v, t, anchor) => s.append('text').attr('class', 'nf-tick-label').attr('x', x(v)).attr('y', H - 6).attr('text-anchor', anchor).text(t);
    ax(0, '0', 'start');
    ax(nor, level === 'expert' ? `smallest normal ${pow2(Math.log2(nor))}` : (W < 520 ? 'smallest full-precision number' : `smallest full-precision number: ${core.plain(nor, 6).zeros > 6 ? `${core.plain(nor, 6).zeros} zeros after the point` : core.plain(nor, 6).text}`), 'middle');
    if (W >= 520) ax(end, level === 'expert' ? pow2(Math.log2(end)) : '', 'end');
    svg.setAttribute('aria-label', `${f.name}: ${nSub} subnormal values between 0 and ${show(nor)}; with flush to zero they all become 0.`);
    note.innerHTML = level === 'expert'
      ? `${f.name}: ${grouped(nSub)} positive subnormals k · ${pow2(Math.log2(sub))} (k = 1 … ${grouped(nSub)}) continue the spacing of the first normal binade down to zero. FTZ replaces subnormal results with ±0; DAZ does the same to inputs.`
      : `${f.short || f.name} keeps ${grouped(nSub)} tiny numbers between 0 and its smallest full-precision number, ${show(nor)}, evenly spaced all the way down to zero. Some hardware takes a shortcut called <strong>flush to zero</strong>: anything in that thin end becomes exactly 0, so a tiny but real value disappears.`;
  }
  ctx.onLevelChange?.((v) => { level = v; draw(); });
  let w = stage.clientWidth;
  new ResizeObserver(() => { if (Math.abs(stage.clientWidth - w) > 1) { w = stage.clientWidth; draw(); } }).observe(stage);
  draw();
}
