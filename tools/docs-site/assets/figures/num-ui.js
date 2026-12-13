// Small UI helpers shared by the num-* figures: elements, a radio-group segmented control with arrow keys,
// a stop slider, and one tooltip per figure that follows hover, keyboard focus and taps.
export const el = (tag, attrs = {}, html = '') => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v);
  if (html) n.innerHTML = html;
  return n;
};
export const grouped = (n) => Number(n).toLocaleString('en-US');

export function segmented(label, options, get, set) {
  const group = el('div', { class: 'nf-seg', role: 'radiogroup', 'aria-label': label });
  const btns = options.map((o) => {
    const b = el('button', { type: 'button', role: 'radio', 'data-v': String(o.value) });
    b.textContent = o.label;
    b.addEventListener('click', () => { set(o.value); paint(); });
    group.append(b);
    return { b, o };
  });
  group.addEventListener('keydown', (e) => {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    const i = btns.findIndex(({ b }) => b.getAttribute('aria-checked') === 'true');
    const j = (Math.max(0, i) + d + btns.length) % btns.length;
    set(btns[j].o.value); paint(); btns[j].b.focus();
  });
  const paint = () => btns.forEach(({ b, o }) => { const on = o.value === get(); b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1; });
  paint();
  return { group, paint };
}

export function tooltip(host) {
  const tip = el('div', { class: 'nf-tip', role: 'tooltip', id: `nf-tip-${Math.random().toString(36).slice(2, 7)}` });
  tip.hidden = true; // a closed tooltip leaves the layout, so it never sits outside the window
  host.append(tip);
  let owner = null;
  const show = (node, strong, text) => {
    tip.innerHTML = '';
    const s = el('strong'); s.textContent = strong;
    const p = el('span'); p.textContent = text;
    tip.append(s, p);
    tip.hidden = false;
    tip.classList.add('is-on');
    const hr = host.getBoundingClientRect();
    const nr = node.getBoundingClientRect();
    const tw = tip.offsetWidth;
    tip.style.left = `${Math.min(Math.max(0, nr.left - hr.left + Math.min(nr.width, 240) / 2 - tw / 2), Math.max(0, hr.width - tw))}px`;
    // Below the target, or above it when the window has no room below.
    const above = nr.bottom + tip.offsetHeight + 10 > innerHeight && nr.top - tip.offsetHeight - 6 > 0;
    tip.style.top = `${above ? nr.top - hr.top - tip.offsetHeight - 6 : nr.bottom - hr.top + 6}px`;
    owner = node; node.setAttribute('aria-describedby', tip.id);
  };
  const hide = () => { tip.classList.remove('is-on'); tip.hidden = true; owner?.removeAttribute('aria-describedby'); owner = null; };
  document.addEventListener('pointerdown', (e) => { if (!host.contains(e.target)) hide(); });
  host.addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
  // Bind hover, focus and tap on a node; content() returns [strong, sentence].
  const bind = (node, content) => {
    node.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') show(node, ...content()); });
    node.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hide(); });
    node.addEventListener('focus', () => show(node, ...content()));
    node.addEventListener('blur', hide);
    node.addEventListener('click', () => (owner === node && tip.classList.contains('is-on') ? hide() : show(node, ...content())));
  };
  return { bind, hide };
}

const CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>';
const WAVE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12c3-4 6-4 9 0s6 4 9 0"/></svg>';
const UP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>';
const ZERO = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="7"/></svg>';
export const BADGE_ICON = { exact: CHECK, rounded: WAVE, subnormal: WAVE, overflow: UP, nan: UP, zero: ZERO };
