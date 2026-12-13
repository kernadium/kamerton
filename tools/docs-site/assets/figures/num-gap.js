// The gap at the top: each type's largest value, the value just below it, and the gap between them, every digit
// exact (BigInt from the double's own bits) and right-aligned in tabular numerals, so a number with more digits
// sticks out further left, with a readable form beside it. Values from num-core.js, the twin of gen/number_formats.py.
import * as core from './num-core.js';
import { el, grouped } from './num-ui.js';
import { readableCount } from './kit-format.js';
import { lv } from './kit.js';

const MAIN = ['fp32', 'bf16', 'fp16', 'e4m3fn', 'e5m2', 'int8', 'int4'];
const EXPERT_EXTRA = ['e4m3fnuz', 'e5m2fnuz'];
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const sup = (n) => String(n).split('').map((c) => SUP[c]).join('');

// A whole number of any size, readable: words up to the trillions, then its number of digits (Simple), or three
// significant digits times a power of ten (Expert). Never e-notation.
function readable(digits) {
  const n = BigInt(digits);
  const len = digits.length;
  const simple = len <= 15 ? (len > 6 ? readableCount(n, 'words') : '') : `a ${len}-digit number`;
  let expert = '';
  if (len > 6) { // three significant digits, half up, in exact integer arithmetic
    const scale = 10n ** BigInt(len - 3);
    let head = (n + scale / 2n) / scale;
    let pow = len - 1;
    if (head >= 1000n) { head /= 10n; pow += 1; }
    const s = head.toString();
    expert = `≈ ${s[0]}.${s.slice(1)} × 10${sup(pow)}`;
  }
  return lv(simple, expert);
}

export default function mount(stage, ctx = {}) {
  let level = ctx.level || 'simple';
  stage.classList.add('nf', 'nf-gap');
  const lead = el('p', { class: 'nf-gap-lead' });
  const box = el('div', { class: 'table-wrap nf-gap-wrap' });
  const note = el('p', { class: 'nf-note' });
  stage.append(lead, box, note);

  function paint() {
    const keys = level === 'expert' ? [...MAIN.slice(0, 5), ...EXPERT_EXTRA, ...MAIN.slice(5)] : MAIN;
    const fp16 = core.FORMATS.fp16;
    const bf16 = core.FORMATS.bf16;
    const bfGap = core.exactDecimal(core.gapAtTop(bf16));
    lead.innerHTML = lv(
      `Near its largest value a type's numbers are far apart. FP16 can store ${grouped(core.predecessorOfLargest(fp16))} and ${grouped(core.largest(fp16))} but nothing in between: anything there rounds to one of the two, a gap of ${grouped(core.gapAtTop(fp16))}. For BF16 the gap at the top is a ${bfGap.length}-digit number.`,
      `Gap at the top = largest finite − its predecessor = 2<sup>e<sub>top</sub> − m</sup>, with e<sub>top</sub> the exponent of the top binade: FP16 ${grouped(core.gapAtTop(fp16))}, BF16 2${sup(Math.round(Math.log2(core.gapAtTop(bf16))))}. Values are exact; the readable column rounds to three significant digits.`);
    const rows = keys.map((k) => {
      const f = core.FORMATS[k];
      const parts = [
        [lv('largest', 'largest finite'), core.exactDecimal(core.largest(f))],
        [lv('the one before it', 'predecessor'), core.exactDecimal(core.predecessorOfLargest(f))],
        [lv('gap', 'gap'), core.exactDecimal(core.gapAtTop(f))],
      ];
      return parts.map(([what, digits], i) => `<tr class="${i === 0 ? 'is-first' : ''}${i === 2 ? ' is-gap' : ''}">${i === 0 ? `<th scope="rowgroup" rowspan="3">${f.name}${f.rule === 'fnuz' ? '<small>no infinity, no −0</small>' : f.rule === 'fn' ? '<small>no infinity</small>' : ''}</th>` : ''}<td class="nf-gap-what">${what}</td><td class="k-n-exact">${core.groupDigits(digits)}</td><td class="k-n-read">${readable(digits)}</td></tr>`).join('');
    }).join('');
    box.innerHTML = `<table class="k-ntable nf-gap-tbl"><caption class="nf-sr">Largest value, the value before it and the gap, every digit</caption>
      <thead><tr><th scope="col">${lv('Type', 'Format')}</th><th scope="col"></th><th scope="col" class="k-n-exact">${lv('every digit', 'exact')}</th><th scope="col" class="k-n-read">${lv('in short', 'approximately')}</th></tr></thead><tbody>${rows}</tbody></table>`;
    note.innerHTML = lv(
      `FP8 comes in two E4M3 variants. This page uses FP8 E4M3FN, which stops at ${grouped(core.largest(core.FORMATS.e4m3fn))}; the FP8 E4M3FNUZ variant stops at ${grouped(core.largest(core.FORMATS.e4m3fnuz))}, with a gap of ${grouped(core.gapAtTop(core.FORMATS.e4m3fnuz))} (shown in the Expert view).`,
      `E4M3FN (no infinity, NaN only at S.1111.111, bias 7) and E4M3FNUZ (no infinity, no −0, NaN at the −0 pattern, bias 8) differ at the top: ${grouped(core.largest(core.FORMATS.e4m3fn))} against ${grouped(core.largest(core.FORMATS.e4m3fnuz))}. Integers step by 1 to the end of their range.`);
  }
  ctx.onLevelChange?.((v) => { level = v; paint(); });
  paint();
}
