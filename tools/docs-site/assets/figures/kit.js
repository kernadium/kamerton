// Shared figure kit: small DOM components the calculator uses and the next pages (route map, number formats)
// will reuse. Styles in kit.css; design rules in DESIGN-NOTES.md. No network: data comes from the page's own
// facts blocks (readFacts) or from site-v2/data through ctx.data, which stays on the same origin.
import { BIN_UNITS, BIN_WORDS, COUNT_GROUPS, COUNT_SI, DEC_UNITS, DEC_WORDS, binary, binaryParts, decimalParts, digitGroups, grouped, parseAmount, size, toBig } from './kit-format.js';

export const el = (tag, attrs = {}, html = '') => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v === true ? '' : v);
  if (html) n.innerHTML = html;
  return n;
};
export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
let uidSeq = 0;
export const uid = (p = 'k') => `${p}${(uidSeq += 1).toString(36)}${Math.random().toString(36).slice(2, 5)}`;
export const reduced = (ctx) => Boolean(ctx?.reducedMotion) || matchMedia('(prefers-reduced-motion: reduce)').matches;
// Both tracks in one string: the CSS shows the span of the active level.
export const lv = (simple, expert = simple) => (simple === expert ? simple : `<span data-level="simple">${simple}</span><span data-level="expert">${expert}</span>`);

// ---- data loading ----
// The build embeds each page's facts as <script type="application/json" id="facts-NAME">.
export function readFacts(name) {
  const node = document.getElementById(`facts-${name}`);
  if (!node) throw new Error(`facts-${name} block missing`);
  return JSON.parse(node.textContent);
}
// Larger data files are fetched from the site's own data/ folder (same origin; never the network beyond it).
export const loadData = (ctx, file) => ctx.data(file);

// ---- provenance: every number says where it comes from ----
const PROV = {
  derived: ['Worked out', 'Derived', 'Calculated from the formulas on this page; nothing here is measured.'],
  read: ['From the maker', 'Read', 'Read from a cited source; the source is named beside it.'],
  machine: ['Read on our machine', 'Read on our machine', 'Read from our own test machine’s settings; the date is given beside it. Not a speed measurement.'],
  asserted: ['Example', 'Asserted', 'An example value we chose to illustrate; not a measurement and not a recommendation.'],
  input: ['Your figure', 'Your input', 'A number you entered; the page adds it as given.'],
};
export function prov(kind, extra = '') {
  const [simple, expert, title] = PROV[kind];
  return `<span class="k-prov" data-kind="${kind}" title="${esc(title)}">${lv(simple, expert)}${extra}</span>`;
}

// ---- tooltip: one per host; follows hover, keyboard focus and taps ----
export function tooltip(host) {
  const tip = el('div', { class: 'k-tip', role: 'tooltip', id: uid('tip') });
  tip.hidden = true; // a closed tooltip leaves the layout, so it never sits outside the window
  host.append(tip);
  let owner = null;
  const show = (node, html, color) => {
    tip.innerHTML = html;
    if (color) tip.style.setProperty('--c', color); else tip.style.removeProperty('--c');
    tip.hidden = false;
    tip.classList.add('is-on');
    const hr = host.getBoundingClientRect();
    const nr = node.getBoundingClientRect();
    const tw = tip.offsetWidth;
    const left = Math.min(Math.max(0, nr.left - hr.left + Math.min(nr.width, 260) / 2 - tw / 2), Math.max(0, hr.width - tw));
    tip.style.left = `${left}px`;
    // Below the target, or above it when the window has no room below.
    const above = nr.bottom + tip.offsetHeight + 12 > innerHeight && nr.top - tip.offsetHeight - 8 > 0;
    tip.style.top = `${above ? nr.top - hr.top - tip.offsetHeight - 8 : nr.bottom - hr.top + 8}px`;
    owner = node;
    node.setAttribute('aria-describedby', tip.id);
  };
  const hide = () => { tip.classList.remove('is-on'); tip.hidden = true; owner?.removeAttribute('aria-describedby'); owner = null; };
  document.addEventListener('pointerdown', (e) => { if (!host.contains(e.target)) hide(); });
  host.addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
  const bind = (node, content) => {
    node.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') show(node, ...content()); });
    node.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hide(); });
    node.addEventListener('focus', () => show(node, ...content()));
    node.addEventListener('blur', hide);
    node.addEventListener('click', () => (owner === node && tip.classList.contains('is-on') ? hide() : show(node, ...content())));
  };
  return { show, hide, bind, el: tip };
}

// ---- segmented control (radio group) with configurator deltas ----
// options: [{ value, label, sub }]; delta(value) returns { text, sign: 'up'|'down'|'same' } or null.
export function segmented({ label, labelHtml, options, get, set, delta, cls = '', disabled }) {
  const wrap = el('div', { class: 'k-field' });
  const id = uid('seg');
  const head = el('div', { class: 'k-field-head' });
  head.append(el('span', { class: 'k-label', id }, labelHtml || esc(label)));
  const group = el('div', { class: `k-seg ${cls}`, role: 'radiogroup', 'aria-labelledby': id });
  const btns = options.map((o) => {
    const b = el('button', { type: 'button', role: 'radio', class: 'k-opt', 'data-v': String(o.value) });
    b.addEventListener('click', () => { if (!b.disabled) { set(o.value); paint(); } });
    group.append(b);
    return { b, o };
  });
  group.addEventListener('keydown', (e) => {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    const live = btns.filter(({ b }) => !b.disabled);
    const i = live.findIndex(({ b }) => b.getAttribute('aria-checked') === 'true');
    const j = (Math.max(0, i) + d + live.length) % live.length;
    set(live[j].o.value); paint(); live[j].b.focus();
  });
  wrap.append(head, group);
  const note = el('p', { class: 'k-hint', hidden: true });
  wrap.append(note);
  function paint() {
    const v = get();
    const off = disabled?.() || null;
    btns.forEach(({ b, o }) => {
      const on = o.value === v;
      b.setAttribute('aria-checked', String(on));
      b.tabIndex = on ? 0 : -1;
      b.disabled = Boolean(off);
      const dl = !on && delta && !off ? delta(o.value) : null;
      const sub = typeof o.sub === 'function' ? o.sub() : o.sub;
      b.innerHTML = `<span class="k-opt-main">${typeof o.label === 'function' ? o.label() : o.label}</span>${sub ? `<span class="k-opt-sub">${sub}</span>` : ''}`
        + (delta ? `<span class="k-delta" data-sign="${dl ? dl.sign : 'none'}">${dl ? dl.text : (on ? '<span class="k-sr">selected</span>' : '')}</span>` : '');
      if (dl) b.setAttribute('aria-description', `${dl.text} compared with the current choice`); else b.removeAttribute('aria-description');
    });
    note.hidden = !off;
    if (off) note.innerHTML = off;
  }
  return { wrap, paint, group };
}

// ---- switch ----
export function toggle({ label, get, set, cls = '' }) {
  const b = el('button', { type: 'button', role: 'switch', class: `k-switch ${cls}` });
  b.innerHTML = `<span class="k-switch-track" aria-hidden="true"><span class="k-switch-thumb"></span></span><span class="k-switch-label">${label}</span>`;
  b.addEventListener('click', () => { set(!get()); paint(); });
  const paint = () => b.setAttribute('aria-checked', String(Boolean(get())));
  paint();
  return { el: b, paint };
}

// ---- stop slider with an inline, editable value ----
// The range input moves over an index of allowed stops; a typed value between stops sits between them.
// Click the value (or press Enter on it) to type: Enter or leaving the field commits, Escape cancels,
// arrow keys step to the next stop, and anything invalid explains itself, then snaps back.
const PENCIL = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M11.1 2.6a1.5 1.5 0 0 1 2.1 2.1L6 11.9l-2.8.7.7-2.8z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>';
export function stopSlider({ label, help, stops, get, set, format, parse, min, max, majors = [], scale = [], scaleFormat, hintText, describe, cls = '' }) {
  const id = uid('sl');
  const wrap = el('div', { class: `k-field k-slider-field ${cls}` });
  const head = el('div', { class: 'k-field-head' });
  const lab = el('label', { for: id, class: 'k-label' }, label);
  const value = el('button', { type: 'button', class: 'k-value', 'aria-label': `${label.replace(/<[^>]+>/g, '')}: edit the value` });
  head.append(lab, value);
  const box = el('div', { class: 'ms-slider' });
  const input = el('input', { type: 'range', id, min: 0, max: stops.length - 1, step: 'any' });
  const bubble = el('span', { class: 'ms-bubble', 'aria-hidden': 'true' });
  const ticks = el('div', { class: 'ms-stops', 'aria-hidden': 'true' });
  box.append(el('div', { class: 'ms-track' }), ticks, input, bubble);
  const labels = el('div', { class: 'ms-scale-labels', 'aria-hidden': 'true' });
  const msg = el('p', { class: 'k-field-msg', 'aria-live': 'polite' });
  wrap.append(head, box);
  if (scale.length) wrap.append(labels);
  wrap.append(msg);
  if (help) wrap.append(el('p', { class: 'k-hint' }, help));
  const pos = (v) => { // fractional index: where v sits among the stops
    if (v <= stops[0]) return 0;
    if (v >= stops[stops.length - 1]) return stops.length - 1;
    const j = stops.findIndex((s) => s >= v);
    if (stops[j] === v) return j;
    const a = stops[j - 1]; const b = stops[j];
    const t = (Math.log(v) - Math.log(a)) / (Math.log(b) - Math.log(a));
    return j - 1 + (Number.isFinite(t) ? t : (v - a) / (b - a));
  };
  const drawTicks = () => {
    ticks.innerHTML = '';
    stops.forEach((s, i) => { const t = el('i', { class: majors.includes(s) ? 'is-major' : '' }); t.style.left = `${(i / (stops.length - 1)) * 100}%`; ticks.append(t); });
    labels.innerHTML = '';
    scale.forEach((s) => { const sp = el('span', {}, (scaleFormat || format)(s)); sp.style.left = `${(pos(s) / (stops.length - 1)) * 100}%`; labels.append(sp); });
  };
  drawTicks();
  let editing = null;
  const paint = () => {
    const v = get();
    const p = pos(v);
    input.max = String(stops.length - 1);
    input.value = String(p);
    box.style.setProperty('--p', (p / (stops.length - 1)).toFixed(4));
    const txt = format(v);
    bubble.textContent = txt;
    if (!editing) value.innerHTML = `<span class="k-value-text">${txt}</span>${PENCIL}`;
    input.setAttribute('aria-valuetext', describe ? describe(v) : txt);
  };
  const stepTo = (dir) => {
    const v = get();
    const next = dir > 0 ? stops.find((s) => s > v) : [...stops].reverse().find((s) => s < v);
    if (next !== undefined) set(next);
  };
  input.addEventListener('input', () => { set(stops[Math.round(Number(input.value))]); paint(); });
  input.addEventListener('keydown', (e) => {
    const k = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 4, PageDown: -4 }[e.key];
    if (k) { e.preventDefault(); for (let n = 0; n < Math.abs(k); n += 1) stepTo(Math.sign(k)); paint(); return; }
    if (e.key === 'Home') { e.preventDefault(); set(stops[0]); paint(); }
    if (e.key === 'End') { e.preventDefault(); set(stops[stops.length - 1]); paint(); }
  });
  ['pointerdown', 'focus'].forEach((ev) => input.addEventListener(ev, () => box.classList.add('is-active')));
  ['pointerup', 'blur'].forEach((ev) => input.addEventListener(ev, () => box.classList.remove('is-active')));
  // ---- typing ----
  const invalid = (why) => {
    wrap.dataset.invalid = '';
    msg.textContent = why;
    editing.classList.remove('is-shake'); void editing.offsetWidth; editing.classList.add('is-shake');
  };
  const close = (commit) => {
    if (!editing) return;
    const field = editing;
    if (commit) {
      const raw = field.value;
      const v = (parse || parseAmount)(raw);
      const bad = !Number.isFinite(v) ? `“${raw}” is not a number. ${hintText || ''}`
        : (v < min || v > max) ? `Choose a value from ${format(min)} to ${format(max)}.`
          : (parse || Number.isInteger(v) ? null : 'Use a whole number, such as 768 or 2k.');
      if (bad) {
        invalid(bad);
        setTimeout(() => { if (editing === field) close(false); }, 1600); // snap back
        return;
      }
      set(v);
    }
    editing = null;
    delete wrap.dataset.invalid;
    if (commit) msg.textContent = '';
    else setTimeout(() => { if (!editing) msg.textContent = ''; }, 2600);
    value.hidden = false;
    field.remove();
    paint();
    value.focus({ preventScroll: true });
  };
  const open = () => {
    if (editing) return;
    editing = el('input', { type: 'text', class: 'k-value-input', inputmode: parse ? 'decimal' : 'numeric', autocomplete: 'off', spellcheck: 'false',
      'aria-label': `${label.replace(/<[^>]+>/g, '')}, type a value`, 'aria-describedby': `${id}-msg` });
    msg.id = `${id}-msg`;
    editing.value = format(get()).replace(/ (bytes|B)$/, '');
    value.hidden = true;
    head.append(editing);
    editing.style.width = `${Math.max(6, editing.value.length + 3)}ch`;
    editing.focus();
    editing.select();
    msg.textContent = hintText || 'Enter to set, Escape to cancel.';
    editing.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); close(true); } else if (e.key === 'Escape') { e.preventDefault(); close(false); } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        e.preventDefault(); stepTo(e.key === 'ArrowUp' ? 1 : -1); editing.value = format(get()).replace(/ (bytes|B)$/, ''); editing.select(); paint();
      }
    });
    editing.addEventListener('input', () => { editing.style.width = `${Math.max(6, editing.value.length + 3)}ch`; delete wrap.dataset.invalid; });
    editing.addEventListener('blur', () => setTimeout(() => { if (editing && document.activeElement !== editing) close(true); }, 0));
  };
  value.addEventListener('click', open);
  return {
    wrap, paint, input,
    setStops(next) { stops = next; drawTicks(); paint(); },
  };
}

// ---- fill gauge: the fill carries the state; the track is a lighter step of the same hue ----
export function gauge() {
  const g = el('div', { class: 'k-gauge', role: 'meter', 'aria-valuemin': '0', 'aria-valuemax': '100' }, '<i></i>');
  return {
    el: g,
    set(fraction, state, label) {
      g.dataset.s = state;
      g.style.setProperty('--f', Math.min(1, Math.max(0, fraction)).toFixed(4));
      g.setAttribute('aria-valuenow', String(Math.round(fraction * 100)));
      g.setAttribute('aria-label', label);
    },
  };
}
export const STATE_ICON = {
  fits: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>',
  tight: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8v5M12 17h.01"/><circle cx="12" cy="12" r="9"/></svg>',
  no: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>',
};
export const STATE_TEXT = { fits: 'Fits', tight: 'Tight', no: 'Does not fit' };
export const stateChip = (s) => `<span class="k-state" data-s="${s}">${STATE_ICON[s]}<span>${STATE_TEXT[s]}</span></span>`;

// ---- big numbers: a place-value table that shows how many digit groups each number has ----
// rows: [{ label, value (Number, BigInt or digit string), note }]; units: 'bytes' or 'count'.
// Each column is one group of three digits (B, kB, MB, GB, ... or ones, thousand, million, ...); the leading
// group is marked, so a number with one more group visibly reaches one column further. The last column names
// the nearest unit; experts also see binary units, and every exact value can be copied.
export function placeValue({ rows, units = 'bytes', level = 'simple', caption = '', copy = true, minGroups = 0 }) {
  // The table is its own size container: narrow, the short form moves under each label and the last column hides.
  const parsed = rows.map((r) => ({ ...r, big: toBig(r.value) }));
  const groupsOf = (n) => digitGroups(n);
  const width = Math.max(minGroups, ...parsed.map((r) => groupsOf(r.big).length));
  const names = units === 'bytes' ? DEC_UNITS : COUNT_GROUPS;
  const wrap = el('div', { class: 'k-pv', 'data-units': units, style: `--cols:${width}` });
  const table = el('table', { class: 'k-pv-table' });
  if (caption) table.append(el('caption', { class: 'k-sr' }, caption));
  const head = el('tr');
  head.append(el('th', { scope: 'col', class: 'k-pv-label' }, '<span class="k-sr">Quantity</span>'));
  for (let g = width - 1; g >= 0; g -= 1) {
    const unitName = units === 'bytes' ? names[g] : (names[g] || '');
    const word = units === 'bytes' ? DEC_WORDS[g] : (names[g] || 'ones');
    const place = ['ones', 'thousands', 'millions', 'billions', 'trillions', 'quadrillions', 'quintillions', 'sextillions', 'septillions'][g];
    head.append(el('th', { scope: 'col', class: 'k-pv-unit', title: units === 'bytes' ? `${word}: each column to the left is 1,000 times more` : word },
      units === 'bytes' ? `${unitName}<small>${place}</small>` : (unitName || 'ones')));
  }
  head.append(el('th', { scope: 'col', class: 'k-pv-near' }, units === 'bytes' ? lv('In short', 'Nearest unit') : lv('In words', 'In words')));
  const thead = el('thead');
  thead.append(head);
  table.append(thead);
  const body = el('tbody');
  parsed.forEach((r) => {
    const tr = el('tr', { 'data-key': r.key || '' });
    const short = units === 'bytes' ? (() => { const [t, u] = decimalParts(r.big, 3); return `${t} ${DEC_UNITS[u]}`; })() : (r.words || '');
    tr.append(el('th', { scope: 'row', class: 'k-pv-label' }, `${r.label}<span class="k-pv-short">${short}</span>`));
    const gs = groupsOf(r.big);
    for (let g = width - 1; g >= 0; g -= 1) {
      const idx = gs.length - 1 - g;
      const td = el('td', { class: 'k-pv-g' });
      if (idx < 0) td.innerHTML = '<span class="k-pv-d is-empty" aria-hidden="true">·</span>';
      else td.innerHTML = `<span class="k-pv-d${idx === 0 ? ' is-lead' : ''}">${gs[idx]}</span>`;
      tr.append(td);
    }
    let near;
    if (units === 'bytes') {
      const [t3, u3] = decimalParts(r.big, 3);
      const [t5, u5] = decimalParts(r.big, 5);
      const [bt, bu, bexact] = binaryParts(r.big, level === 'expert' ? 5 : 3);
      near = `<b title="${t3} ${DEC_WORDS[u3]}">${t3} ${DEC_UNITS[u3]}</b>${lv('',
        ` <span class="k-pv-alt">${t5} ${DEC_UNITS[u5]} · ${bexact ? 'exactly ' : ''}${bt} ${BIN_UNITS[bu]}</span>`)}`;
      void BIN_WORDS;
    } else {
      near = `<b>${r.words || ''}</b>`;
    }
    const td = el('td', { class: 'k-pv-near' }, near);
    if (copy) {
      const b = el('button', { type: 'button', class: 'k-copy', 'aria-label': `Copy the exact value of ${r.label.replace(/<[^>]+>/g, '')}`, title: 'Copy the exact value' },
        '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5" y="5" width="8.5" height="8.5" rx="2" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M3 10.5V4a1.5 1.5 0 0 1 1.5-1.5H11" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>');
      b.addEventListener('click', async () => {
        const text = r.big.toString();
        try { await navigator.clipboard.writeText(text); b.dataset.done = 'Copied'; } catch { b.dataset.done = text; }
        setTimeout(() => delete b.dataset.done, 1400);
      });
      td.append(b);
    }
    tr.append(td);
    tr.setAttribute('aria-label', `${r.label.replace(/<[^>]+>/g, '')}: ${grouped(r.big)} ${units === 'bytes' ? 'bytes' : ''}`);
    body.append(tr);
  });
  table.append(body);
  const scroll = el('div', { class: 'k-pv-scroll' });
  scroll.append(table);
  wrap.append(scroll);
  return wrap;
}

// ---- exact digits beside a readable form, in aligned table columns ----
// A big number keeps its exact digits, grouped, right-aligned in tabular numerals, so a number with one more group
// of digits visibly sticks out one group further left; its readable form sits in its own aligned column: bytes in
// decimal units (2.35 GB), counts in words (Simple: 1.38 trillion) or SI prefixes with the word on hover (Expert:
// 1.38 T). Both come from the same exact integer, so they always agree (tests/model_size checks the formatters).
export function readableHtml(v, kind = 'bytes') {
  const [t, u] = decimalParts(v, 3);
  if (kind === 'bytes') return `<span class="k-n-v">${t}</span><span class="k-n-u">${DEC_UNITS[u]}</span>`;
  if (!u) return `<span class="k-n-v">${t}</span><span class="k-n-u"></span>`;
  return `<span class="k-n-v">${t}</span><span class="k-n-u">${lv(COUNT_GROUPS[u], `<abbr title="${t} ${COUNT_GROUPS[u]}">${COUNT_SI[u]}</abbr>`)}</span>`;
}
export const numCells = (v, kind = 'bytes') => `<td class="k-n-exact">${grouped(v)}</td><td class="k-n-read">${readableHtml(v, kind)}</td>`;
export const numHead = (label, sub = '') => `<th scope="col" class="k-n-exact">${label}${sub ? `<small>${sub}</small>` : ''}</th>`
  + `<th scope="col" class="k-n-read"><span class="k-sr">${label.replace(/<[^>]+>/g, '')}, </span>${lv('in short', 'readable')}</th>`;

// ---- readable numbers in sentences that reveal and copy their exact value ----
// exactValue(v, text) is a quiet button that shows the readable form (1.37 GB); hover, keyboard focus or a tap shows
// every digit, and a click or tap copies them (digits only). One tooltip per host, reached by event delegation.
export const exactValue = (v, text, unit = 'bytes') => `<button type="button" class="k-exact" data-exact="${toBig(v)}" data-unit="${unit}">${text}</button>`;
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* fall back below */ }
  try {
    const t = el('textarea', { 'aria-hidden': 'true', style: 'position:fixed;opacity:0;pointer-events:none' });
    t.value = text; document.body.append(t); t.select();
    const ok = document.execCommand('copy'); t.remove(); return ok;
  } catch { return false; }
}
export function exactValues(host, tip) {
  const content = (b, note) => {
    const n = b.dataset.exact;
    const bytes = b.dataset.unit === 'bytes';
    const alt = bytes ? lv('', `<span class="k-tip-alt">${size(n, 5)} · ${binary(n, 5)}</span>`) : '';
    return `<strong>${grouped(n)} ${bytes ? 'bytes' : esc(b.dataset.unit)}</strong>${alt}<span>${note || lv('Every digit. Click or tap to copy them.', 'Exact. Click or tap to copy the digits.')}</span>`;
  };
  const at = (e) => e.target.closest?.('.k-exact');
  host.addEventListener('pointerover', (e) => { const b = at(e); if (b && e.pointerType === 'mouse') tip.show(b, content(b)); });
  host.addEventListener('pointerout', (e) => { const b = at(e); if (b && e.pointerType === 'mouse' && !b.contains(e.relatedTarget)) tip.hide(); });
  host.addEventListener('focusin', (e) => { const b = at(e); if (b) tip.show(b, content(b)); });
  host.addEventListener('focusout', (e) => { if (at(e)) tip.hide(); });
  host.addEventListener('click', async (e) => {
    const b = at(e);
    if (!b) return;
    const ok = await copyText(b.dataset.exact);
    tip.show(b, content(b, ok ? 'Copied the digits.' : 'Copying is not available here: the digits are above.'));
  });
}

// ---- searchable drop-down, grouped by kind (an ARIA combobox with a listbox) ----
// items(): [{ id, group, label, sub (html), meta (html), keywords, disabled }]; groups: [{ id, label }].
// Typing filters; ArrowDown and ArrowUp move through the options (opening the list); Enter or a click chooses one;
// Escape closes the list, then clears the text. onEnter(item) runs when Enter is pressed again on a chosen item.
const CHEVRON = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const SEARCH = '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.3" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M10.3 10.3 13.5 13.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>';
export function searchSelect({ label, placeholder = '', groups, items, onChoose, onEnter, empty = 'Nothing matches.', cls = '' }) {
  const id = uid('ss');
  const wrap = el('div', { class: `k-ss ${cls}` });
  const lab = el('label', { class: 'k-label', for: `${id}-in`, id: `${id}-lab` }, label);
  const box = el('div', { class: 'k-ss-box' });
  const input = el('input', { id: `${id}-in`, type: 'text', class: 'k-ss-input', role: 'combobox', 'aria-autocomplete': 'list',
    'aria-expanded': 'false', 'aria-controls': `${id}-list`, autocomplete: 'off', spellcheck: 'false', placeholder });
  const btn = el('button', { type: 'button', class: 'k-ss-toggle', tabindex: '-1', 'aria-label': `${label.replace(/<[^>]+>/g, '')}: show every option` }, CHEVRON);
  const list = el('div', { id: `${id}-list`, class: 'k-ss-list', role: 'listbox', 'aria-labelledby': `${id}-lab`, hidden: true });
  box.append(el('span', { class: 'k-ss-icon', 'aria-hidden': 'true' }, SEARCH), input, btn, list);
  wrap.append(lab, box);
  let open = false;
  let active = -1;
  let order = [];
  let chosen = null;
  const norm = (t) => String(t).toLowerCase().normalize('NFKD').replace(/[^a-z0-9.]+/g, ' ');
  const groupLabel = (gid) => groups.find((g) => g.id === gid)?.label || '';
  function render() {
    const q = norm(input.value).trim().split(/\s+/).filter(Boolean);
    const browsing = chosen && input.value === chosen.label;
    const hits = items().filter((it) => browsing || q.every((w) => norm(`${it.label} ${it.keywords || ''} ${groupLabel(it.group)}`).includes(w)));
    order = groups.flatMap((g) => hits.filter((it) => it.group === g.id));
    list.innerHTML = '';
    if (!order.length) list.append(el('div', { class: 'k-ss-empty' }, esc(empty)));
    groups.forEach((g) => {
      const its = order.filter((it) => it.group === g.id);
      if (!its.length) return;
      const gid = `${id}-g-${g.id}`;
      const grp = el('div', { role: 'group', 'aria-labelledby': gid, class: 'k-ss-group' });
      grp.append(el('div', { id: gid, class: 'k-ss-ghead' }, esc(g.label)));
      its.forEach((it) => {
        const opt = el('div', { id: `${id}-o-${it.id}`, role: 'option', class: 'k-ss-opt', 'data-id': it.id,
          'aria-selected': String(chosen?.id === it.id), 'aria-disabled': it.disabled ? 'true' : null },
        `<span class="k-ss-main"><span class="k-ss-label">${esc(it.label)}</span>${it.sub ? `<span class="k-ss-sub">${it.sub}</span>` : ''}</span>${it.meta ? `<span class="k-ss-meta">${it.meta}</span>` : ''}`);
        opt.addEventListener('pointerdown', (e) => e.preventDefault()); // keep the focus in the input
        opt.addEventListener('click', () => { if (!it.disabled) choose(it); });
        grp.append(opt);
      });
      list.append(grp);
    });
    if (active >= order.length) active = -1;
    paintActive();
  }
  function paintActive() {
    const opts = [...list.querySelectorAll('.k-ss-opt')];
    opts.forEach((o, i) => o.classList.toggle('is-active', i === active));
    if (opts[active]) { input.setAttribute('aria-activedescendant', opts[active].id); opts[active].scrollIntoView({ block: 'nearest' }); } else input.removeAttribute('aria-activedescendant');
  }
  function setOpen(v) {
    open = v;
    list.hidden = !v;
    input.setAttribute('aria-expanded', String(v));
    wrap.classList.toggle('is-open', v);
    if (v) render(); else { active = -1; input.removeAttribute('aria-activedescendant'); }
  }
  function move(d) {
    if (!open) setOpen(true);
    const n = order.length;
    if (!n || order.every((it) => it.disabled)) return;
    let j = active < 0 && d < 0 ? 0 : active;
    do { j = (j + d + n) % n; } while (order[j].disabled);
    active = j;
    paintActive();
  }
  function choose(it) {
    chosen = it;
    input.value = it.label;
    setOpen(false);
    onChoose?.(it);
  }
  input.addEventListener('input', () => {
    if (chosen) { chosen = null; onChoose?.(null); }
    active = -1;
    setOpen(true);
    active = order.findIndex((it) => !it.disabled);
    paintActive();
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); move(1); } else if (e.key === 'ArrowUp') { e.preventDefault(); move(-1); } else if (e.key === 'Enter') {
      if (open && active >= 0) { e.preventDefault(); choose(order[active]); } else if (!open && chosen && onEnter) { e.preventDefault(); onEnter(chosen); }
    } else if (e.key === 'Escape') {
      if (open) { e.preventDefault(); e.stopPropagation(); setOpen(false); } else if (input.value) { e.preventDefault(); input.value = ''; if (chosen) { chosen = null; onChoose?.(null); } }
    } else if (e.key === 'Tab' && open) setOpen(false);
  });
  input.addEventListener('click', () => setOpen(!open));
  btn.addEventListener('pointerdown', (e) => e.preventDefault());
  btn.addEventListener('click', () => { input.focus(); setOpen(!open); });
  input.addEventListener('blur', () => setTimeout(() => { if (!wrap.contains(document.activeElement)) setOpen(false); }, 0));
  return {
    wrap, input,
    refresh() { if (open) render(); },
    clear() { chosen = null; input.value = ''; onChoose?.(null); },
    get chosen() { return chosen; },
  };
}

// ---- stacked horizontal bar with direct labels (D3) ----
// parts: [{ key, value, name, color (CSS value), ink: 'light'|'dark', group, hatch }]; returns the joined groups.
// A label is drawn inside a part only when the measured text fits with padding; otherwise the legend, the
// tooltip and the table view carry it. Parts are separated by a 2px surface gap, groups by a wider one.
const measureCanvas = typeof document !== 'undefined' ? document.createElement('canvas').getContext('2d') : null;
export function textWidth(text, font = '600 12px Inter, ui-sans-serif, system-ui, sans-serif') {
  if (!measureCanvas) return text.length * 6.8;
  measureCanvas.font = font;
  return measureCanvas.measureText(text).width;
}
export function stackedBar(sel, { parts, x, y, height = 28, gap = 2, groupGap = 6, duration = 0, label, onPart }) {
  const d3 = window.d3;
  let acc = 0;
  let prevGroup = null;
  const laid = [];
  parts.forEach((p) => {
    if (p.value <= 0) return;
    const shift = prevGroup !== null && p.group !== prevGroup ? groupGap : (prevGroup === null ? 0 : gap);
    laid.push({ ...p, x0: x(acc), x1: x(acc + p.value), shift });
    acc += p.value;
    prevGroup = p.group;
  });
  // Turn exact positions into blocks with gaps, never narrower than 0.
  laid.forEach((p, i) => {
    const next = laid[i + 1];
    const left = p.x0 + (i ? p.shift / 2 : 0);
    const right = p.x1 - (next ? next.shift / 2 : 0);
    p.bx = left; p.bw = Math.max(0, right - left);
  });
  const g = sel.selectAll('g.k-part').data(laid, (d) => d.key).join((en) => {
    const gg = en.append('g').attr('class', 'k-part').attr('tabindex', 0).attr('role', 'img');
    gg.append('rect').attr('class', 'k-part-fill').attr('y', y).attr('height', height).attr('rx', 4).attr('x', (d) => d.bx).attr('width', 0);
    gg.append('rect').attr('class', 'k-part-hatch').attr('y', y).attr('height', height).attr('rx', 4);
    gg.append('rect').attr('class', 'k-part-ring').attr('y', y - 3).attr('height', height + 6).attr('rx', 6);
    gg.append('rect').attr('class', 'k-part-hit').attr('y', y - 8).attr('height', height + 16);
    gg.append('text').attr('class', 'k-part-text').attr('y', y + height / 2 + 4);
    return gg;
  });
  g.each(function (d) {
    const s = d3.select(this);
    s.attr('data-key', d.key).attr('aria-label', label ? label(d) : `${d.name}`);
    s.select('.k-part-fill').style('fill', d.color).transition().duration(duration).attr('x', d.bx).attr('width', d.bw).attr('y', y);
    s.select('.k-part-hatch').attr('display', d.hatch ? null : 'none').attr('x', d.bx).attr('width', d.bw).attr('y', y);
    s.select('.k-part-ring').attr('x', d.bx - 3).attr('width', d.bw + 6).attr('y', y - 3);
    s.select('.k-part-hit').attr('x', d.bx - 2).attr('width', Math.max(d.bw + 4, 12)).attr('y', y - 8);
    const t = s.select('.k-part-text').attr('y', y + height / 2 + 4).attr('x', d.bx + 8).attr('data-ink', d.ink || 'light');
    const options = [d.full, d.name, d.short].filter(Boolean);
    const fit = options.find((txt) => textWidth(txt) + 16 <= d.bw);
    t.text(fit || '');
  });
  if (onPart) g.on('pointerenter', (e, d) => onPart('enter', e.currentTarget, d)).on('pointerleave', (e, d) => onPart('leave', e.currentTarget, d))
    .on('focus', (e, d) => onPart('enter', e.currentTarget, d)).on('blur', (e, d) => onPart('leave', e.currentTarget, d))
    .on('click', (e, d) => onPart('click', e.currentTarget, d));
  return laid;
}

// Group brackets under a bar: [{ x0, x1, text, minX, maxX }]. A label that would overlap the one before it
// drops to a second line, aligned to stay inside the figure. Returns the number of label lines used.
export function brackets(sel, items, { y }) {
  let lines = 1;
  let prevRight = -Infinity;
  sel.selectAll('g.k-bracket').data(items, (d) => d.key).join((en) => {
    const gg = en.append('g').attr('class', 'k-bracket');
    gg.append('path');
    gg.append('text');
    return gg;
  }).each(function (d) {
    const s = window.d3.select(this);
    const w = d.x1 - d.x0;
    s.attr('data-key', d.key);
    s.select('path').attr('d', `M${d.x0 + 1},${y} v6 H${d.x1 - 1} v-6`).attr('display', w > 6 ? null : 'none');
    const tw = textWidth(d.text, '600 12px Inter, ui-sans-serif, system-ui, sans-serif');
    let tx = (d.x0 + d.x1) / 2 - tw / 2;
    tx = Math.max(0, Math.min(Math.max(tx, d.minX ?? 0), (d.maxX ?? 1e9) - tw));
    let ty = y + 22;
    if (tx < prevRight + 10) { ty += 16; lines = 2; tx = Math.max(0, Math.min((d.x0 + d.x1) / 2 - tw / 2, (d.maxX ?? 1e9) - tw)); }
    prevRight = tx + tw;
    s.select('text').attr('x', tx).attr('y', ty).text(d.text);
  });
  return lines;
}
