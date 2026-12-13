// Try a number: what each type actually stores for a typed value, with the error, and overflow or zero
// marked plainly. Rounding is num-core.js roundTo (round to nearest, ties to even, from the 64-bit value).
// The bit cells follow the existing BF16/FP32 bit explorer (gpu-bits): sign, exponent and fraction fields.
import * as core from './num-core.js';
import { BADGE_ICON, el, grouped } from './num-ui.js';

const SIMPLE_CHIPS = ['3.14159', '70000', '0.1', '1/3', '448', '65504', '0.00001', '-2.5'];
const EXPERT_CHIPS = ['1e-40', '3.4e38', '464', '65520'];

function parse(text) {
  const t = text.trim().replace(/[−–]/g, '-').replace(/[\s_]/g, '').replace(/,(?=\d{3}(\D|$))/g, '');
  if (!t) return null;
  if (/^-?(\d+\.?\d*|\.\d+)\/-?(\d+\.?\d*|\.\d+)$/.test(t)) { const [a, b] = t.split('/').map(Number); return a / b; }
  if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t)) return null;
  return Number(t);
}

export default function mount(stage, ctx = {}) {
  let level = ctx.level || 'simple';
  stage.classList.add('nf', 'nf-try');
  const uid = `nt${Math.random().toString(36).slice(2, 7)}`;
  const inputRow = el('div', { class: 'nf-input' });
  const label = el('label', { for: `${uid}-in` }, 'Type a number');
  const input = el('input', { id: `${uid}-in`, type: 'text', inputmode: 'decimal', autocomplete: 'off', spellcheck: 'false', value: '3.14159', 'aria-describedby': `${uid}-live` });
  inputRow.append(label, input);
  const chips = el('div', { class: 'nf-chips', role: 'group', 'aria-label': 'Example numbers' });
  const legend = el('ul', { class: 'nf-legend', 'aria-hidden': 'true' },
    '<li style="--hue: var(--nf-sign)"><i></i>sign</li><li style="--hue: var(--nf-exp)"><i></i>exponent: the scale</li><li style="--hue: var(--nf-frac)"><i></i>fraction: the digits</li>');
  const results = el('div', { class: 'nf-results', role: 'list' });
  const live = el('p', { class: 'nf-sr', id: `${uid}-live`, 'aria-live': 'polite' });
  stage.append(inputRow, chips, results, legend, live);

  function paintChips() {
    chips.innerHTML = '';
    [...SIMPLE_CHIPS, ...(level === 'expert' ? EXPERT_CHIPS : [])].forEach((v) => {
      const b = el('button', { type: 'button', class: 'nf-chip', 'aria-pressed': String(input.value === v) });
      b.textContent = v.replace('-', '−');
      b.addEventListener('click', () => { input.value = v; update(); });
      chips.append(b);
    });
  }

  const rowEls = core.MAIN.map((k) => {
    const f = core.FORMATS[k];
    const row = el('div', { class: 'nf-res', role: 'listitem' });
    const nm = el('div', { class: 'nf-name' });
    const stored = el('div', { class: 'nf-stored' });
    const badge = el('span', { class: 'nf-badge' });
    const err = el('div', { class: 'nf-err' });
    const bits = el('div', { class: 'nf-bits', 'aria-hidden': 'true' });
    row.append(nm, stored, badge, err, bits);
    results.append(row);
    return { k, f, row, nm, stored, badge, err, bits };
  });

  function show(v) { // plain digits; long runs of zeros after the point are counted, not printed
    const p = core.plain(v, 9);
    if (p.zeros > 6) {
      const sign = p.neg ? '−' : '';
      return `${sign}0.000…000${p.digits} <small>(${p.zeros} zeros after the point)</small>`;
    }
    return p.text;
  }
  const pct = (r) => {
    const p = core.plain(r * 100, 2);
    return p.zeros > 6 ? `less than one millionth of a percent` : `${p.text}%`;
  };

  function badgeFor(r, f) {
    const s = r.status;
    const text = {
      exact: 'Exact',
      rounded: 'Rounded',
      subnormal: level === 'expert' ? 'Subnormal' : 'Rounded, thin end',
      zero: 'Became zero',
      overflow: f.int ? 'Too big: clamped' : (f.rule === 'ieee' ? 'Too big: infinity' : 'Too big: not a number'),
      nan: 'Not a number',
    }[s];
    return `${BADGE_ICON[s] || ''}<span>${text}</span>`;
  }

  function update() {
    const x = parse(input.value);
    chips.querySelectorAll('.nf-chip').forEach((b) => b.setAttribute('aria-pressed', String(b.textContent === input.value.replace('-', '−'))));
    if (x === null || Number.isNaN(x)) {
      input.setAttribute('aria-invalid', 'true');
      live.textContent = 'That is not a number. Try 3.14159 or 70000.';
      return;
    }
    input.removeAttribute('aria-invalid');
    const summary = [];
    rowEls.forEach(({ f, row, nm, stored, badge, err, bits }) => {
      const r = core.roundTo(x, f);
      const name = level === 'expert' ? f.name : (f.short || f.name);
      nm.innerHTML = `<b></b><span>${core.bitsOf(f)} bits</span>`;
      nm.querySelector('b').textContent = name;
      row.dataset.s = r.status;
      badge.dataset.s = r.status;
      badge.innerHTML = badgeFor(r, f);
      if (r.status === 'overflow') {
        const max = core.largest(f);
        stored.innerHTML = f.int ? `${grouped(r.value)} <small>(clamped)</small>` : (f.rule === 'ieee' ? `${x < 0 ? '−' : ''}infinity` : 'not a number');
        err.innerHTML = `The largest ${name} can hold is ${show(max)}.${!f.int && f.rule !== 'ieee' ? (level === 'expert' ? ' E4M3FN has no infinity: a non-saturating conversion gives NaN, a saturating one gives the largest value.' : ' This type has no “infinity”, so the result is “not a number”.') : ''}`;
      } else {
        const v = r.value;
        stored.innerHTML = show(v);
        const e = Math.abs(v - x);
        if (r.status === 'exact') err.textContent = 'Nothing lost: this number fits exactly.';
        else if (r.status === 'zero') err.innerHTML = `Too small for this type: it became 0, an error of all ${show(Math.abs(x))}.`;
        else err.innerHTML = `Off by ${show(e)}${x !== 0 ? `, which is ${pct(e / Math.abs(x))} of the number` : ''}.${f.int ? ' Whole numbers only, with no scale.' : ''}${level === 'expert' && !f.int ? ` Exact: ${core.exactDecimal(v)}.` : ''}`;
      }
      // bit cells
      bits.innerHTML = '';
      const n = core.bitsOf(f);
      const word = r.bits >>> 0;
      for (let i = n - 1; i >= 0; i -= 1) {
        const bit = Math.floor(word / 2 ** i) % 2;
        const field = f.int ? 'f' : (i === n - 1 ? 's' : (i >= f.m ? 'e' : 'f'));
        const gap = !f.int && (i === n - 2 || i === f.m - 1);
        const c = el('span', { class: `nf-bit ${field}${bit ? ' on' : ''}${gap ? ' gap' : ''}` });
        c.textContent = String(bit);
        bits.append(c);
      }
      summary.push(`${name}: ${r.status === 'overflow' ? 'too big' : core.plain(r.value, 9).text}`);
    });
    live.textContent = summary.join('. ');
  }

  input.addEventListener('input', update);
  ctx.onLevelChange?.((v) => { level = v; paintChips(); update(); });
  paintChips();
  update();
}
