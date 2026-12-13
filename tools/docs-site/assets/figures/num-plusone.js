// Keep adding 1: a counter that stores every result in the chosen type, so it visibly gets stuck where adding 1
// rounds back to the same number, 2^(fraction bits + 1). Every value comes from num-core.js (exact rounding, ties to
// even), the twin of gen/number_formats.py; nothing here is typed in. A table lists that limit for every type.
import * as core from './num-core.js';
import { el, grouped, segmented } from './num-ui.js';
import { readableCount } from './kit-format.js';
import { lv } from './kit.js';

const TYPES = ['bf16', 'fp16', 'fp32', 'e4m3fn', 'e5m2'];
const EXPERT_EXTRA = ['e4m3fnuz', 'e5m2fnuz'];
const BEFORE = 3; // the counter starts this many below the limit
const PLUS = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3.5v9M3.5 8h9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>';

export default function mount(stage, ctx = {}) {
  let level = ctx.level || 'simple';
  let key = 'bf16';
  let value = 0;
  let log = [];
  stage.classList.add('nf', 'nf-plus');
  const head = el('div', { class: 'nf-plus-head' });
  const seg = segmented('Type', TYPES.map((k) => ({ value: k, label: core.FORMATS[k].name })), () => key, (k) => { key = k; reset(); });
  head.append(seg.group);
  const card = el('div', { class: 'nf-plus-card' });
  const big = el('div', { class: 'nf-plus-value', 'aria-hidden': 'true' });
  const buttons = el('div', { class: 'nf-plus-buttons' });
  const add = el('button', { type: 'button', class: 'nf-plus-add' }, `${PLUS}<span>Add 1</span>`);
  const again = el('button', { type: 'button', class: 'nf-plus-again' }, 'Start again');
  buttons.append(add, again);
  const line = el('div', { class: 'nf-plus-line', 'aria-hidden': 'true' });
  const steps = el('ol', { class: 'nf-plus-log', 'aria-label': 'What each press did' });
  const status = el('p', { class: 'nf-plus-status', 'aria-live': 'polite' });
  card.append(big, buttons, line, steps, status);
  const table = el('div', { class: 'nf-plus-table table-wrap' });
  stage.append(head, card, table);

  const fmt = () => core.FORMATS[key];
  const limit = () => core.integerLimit(fmt());
  const store = (x) => core.roundTo(x, fmt()).value;
  function reset() { value = limit() - BEFORE; log = []; paint(); }
  add.addEventListener('click', () => {
    const next = store(value + 1);
    log.push({ from: value, to: next });
    value = next;
    paint();
  });
  again.addEventListener('click', () => { reset(); add.focus(); });

  function paint() {
    seg.paint();
    const L = limit();
    const stuck = log.length > 0 && log.at(-1).to === log.at(-1).from;
    big.innerHTML = `<span class="nf-plus-num">${grouped(value)}</span><span class="nf-plus-in">${lv(`stored in ${fmt().name}`, `${fmt().name}, round to nearest, ties to even`)}</span>`;
    big.classList.toggle('is-stuck', stuck);
    add.disabled = stuck;
    // the whole numbers around the limit: a dot where the type stores that number exactly
    const from = L - 4; const to = L + 8;
    line.innerHTML = Array.from({ length: to - from + 1 }, (_, i) => {
      const n = from + i;
      const ok = core.roundTo(n, fmt()).status === 'exact';
      return `<span class="nf-plus-tick${ok ? ' is-stored' : ''}${n === value ? ' is-here' : ''}${n === L ? ' is-limit' : ''}"><i></i><b>${grouped(n)}</b></span>`;
    }).join('');
    steps.innerHTML = log.slice(-5).map((s) => `<li class="${s.to === s.from ? 'is-stuck' : ''}">${grouped(s.from)} + 1 = <b>${grouped(s.to)}</b>${s.to === s.from ? ` <span>${lv('stuck', 'rounded back')}</span>` : ''}</li>`).join('');
    const nb = L + 2;
    status.innerHTML = stuck
      ? lv(`Stuck. ${fmt().name} stores every whole number up to ${grouped(L)}; above it, the numbers it can store are at least two apart. ${grouped(L)} + 1 = ${grouped(L + 1)} lies exactly halfway between ${grouped(L)} and ${grouped(nb)}, and a tie goes to the “even” neighbour, which is ${grouped(L)} itself. So ${grouped(L)} is the first whole number where adding 1 rounds back to the same number.`,
        `${grouped(L)} = 2^${fmt().m + 1}: the spacing doubles to 2 at 2^${fmt().m + 1}, so ${grouped(L)} + 1 is a tie between ${grouped(L)} and ${grouped(nb)}; round-to-nearest-even keeps the even significand, ${grouped(L)}. This is the consecutive-integer limit. Above it, +1 sometimes reaches the next stored value and sometimes rounds back.`)
      : log.length
        ? lv(`${grouped(value)} is stored exactly. Keep pressing: whole numbers count up one by one until ${grouped(L)}.`, `Exact so far; every integer up to 2^${fmt().m + 1} = ${grouped(L)} is representable.`)
        : lv(`Press “Add 1”. The counter starts at ${grouped(value)} and stores every result in ${fmt().name}.`, `Start at 2^${fmt().m + 1} − ${BEFORE}; each press stores x + 1 in ${fmt().name}.`);
    // where +1 stops, for every type
    const keys = level === 'expert' ? [...TYPES, ...EXPERT_EXTRA] : TYPES;
    const rows = keys.map((k) => {
      const f = core.FORMATS[k]; const n = core.integerLimit(f);
      return `<tr${k === key ? ' class="is-current"' : ''}><th scope="row">${f.name}</th><td class="k-n-exact">${grouped(n)}</td><td class="k-n-read">${lv(n >= 1e6 ? readableCount(n, 'words') : '', `2<sup>${f.m + 1}</sup>`)}</td></tr>`;
    }).join('');
    table.innerHTML = `<table class="k-ntable nf-plus-tbl"><caption>${lv('Where adding 1 stops working', 'Consecutive-integer limit 2^(m + 1)')}</caption>
      <thead><tr><th scope="col">${lv('Type', 'Format')}</th><th scope="col" class="k-n-exact">${lv('every whole number up to', 'limit')}</th><th scope="col" class="k-n-read">${lv('in words', 'as a power of two')}</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  ctx.onLevelChange?.((v) => { level = v; paint(); });
  reset();
}
