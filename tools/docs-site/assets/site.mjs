// The page shell: theme, reading level, drawer, contents, copy, terms, search, figures and labs.
// Bundled at build time into one classic script; data arrives as classic data scripts in
// window.KAMERTON.data, so every page also works opened straight from disk.
import {initCodeSwitch} from './code-switch.mjs';
import {findMatchedAlias, normalizeSearchText, resolveLevel, searchIndex, searchWithMatches, TERM_ID_RE} from './search.mjs';

const root = document.documentElement;
const site = window.KAMERTON;
const LEVEL_KEY = 'kamerton-docs-level';
const THEME_KEY = 'kamerton-docs-theme';
const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* storage is optional */ } },
};

function signal(value) {
  const listeners = new Set();
  return {
    get: () => value,
    set(next) { if (next === value) return; value = next; listeners.forEach((listener) => listener(next)); },
    subscribe(listener) { listeners.add(listener); return () => listeners.delete(listener); },
  };
}

const lightQuery = matchMedia('(prefers-color-scheme: light)');
const motionQuery = matchMedia('(prefers-reduced-motion: reduce)');
const effectiveTheme = () => root.dataset.theme || (lightQuery.matches ? 'light' : 'dark');
const theme = signal(effectiveTheme());
const level = signal(resolveLevel(root.dataset.levelActive));

// ---- theme ----
lightQuery.addEventListener('change', () => theme.set(effectiveTheme()));
document.querySelector('[data-theme-toggle]')?.addEventListener('click', () => {
  const next = effectiveTheme() === 'dark' ? 'light' : 'dark';
  const apply = () => { root.dataset.theme = next; store.set(THEME_KEY, next); theme.set(next); };
  if (document.startViewTransition && !motionQuery.matches) document.startViewTransition(apply); else apply();
});

// ---- reading level: one choice for the whole site, already applied before first paint ----
const levelSwitch = document.querySelector('[data-level-switch]');
function paintSwitch() {
  if (!levelSwitch) return;
  let active = null;
  levelSwitch.querySelectorAll('[data-level-choice]').forEach((button) => {
    const on = button.dataset.levelChoice === level.get();
    button.setAttribute('aria-checked', String(on));
    button.tabIndex = on ? 0 : -1;
    if (on) active = button;
  });
  if (active) {
    levelSwitch.style.setProperty('--thumb-x', `${active.offsetLeft - 3}px`);
    levelSwitch.style.setProperty('--thumb-w', `${active.offsetWidth}px`);
  }
}
level.subscribe((value) => {
  root.dataset.levelActive = value;
  store.set(LEVEL_KEY, value);
  const address = new URL(location.href);
  if (address.searchParams.get('level') !== value) {
    address.searchParams.set('level', value);
    try { history.replaceState(history.state, '', address); } catch { /* file pages may refuse */ }
  }
  paintSwitch();
  document.dispatchEvent(new CustomEvent('kamerton:level-change', { detail: { level: value } }));
});
levelSwitch?.addEventListener('click', (event) => {
  const button = event.target.closest('[data-level-choice]');
  if (button) level.set(resolveLevel(button.dataset.levelChoice));
});
levelSwitch?.addEventListener('keydown', (event) => {
  if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
  event.preventDefault();
  level.set(level.get() === 'simple' ? 'expert' : 'simple');
  levelSwitch.querySelector(`[data-level-choice="${level.get()}"]`)?.focus();
});
paintSwitch();
document.fonts?.ready.then(paintSwitch);
addEventListener('resize', paintSwitch);

// ---- site-wide language and engine code switch ----
initCodeSwitch({ root, document, window, store, catalog: site.data['code-catalog'] });

// ---- wide inline formulas get their own scrollable line instead of widening the page ----
const inlineFormulas = [...document.querySelectorAll('.prose span.tex')];
function fitFormulas() {
  inlineFormulas.forEach((formula) => formula.classList.remove('is-wide'));
  inlineFormulas.filter((formula) => {
    const column = formula.closest('p, li, dd, figcaption, blockquote');
    if (!column) return false;
    const style = getComputedStyle(column);
    const room = column.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    return formula.getBoundingClientRect().width > room;
  }).forEach((formula) => formula.classList.add('is-wide'));
}
if (inlineFormulas.length) {
  let timer = 0;
  fitFormulas();
  document.fonts?.ready.then(fitFormulas);
  addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(fitFormulas, 100); });
  level.subscribe(() => requestAnimationFrame(fitFormulas));
}

// ---- phone drawer ----
const drawerButton = document.querySelector('[data-drawer-toggle]');
const scrim = document.querySelector('.drawer-scrim');
function drawer(open) {
  root.classList.toggle('drawer-open', open);
  drawerButton?.setAttribute('aria-expanded', String(open));
  if (scrim) scrim.hidden = !open;
  if (open) document.querySelector('#sidebar a')?.focus();
}
drawerButton?.addEventListener('click', () => drawer(!root.classList.contains('drawer-open')));
scrim?.addEventListener('click', () => drawer(false));
addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && root.classList.contains('drawer-open')) { drawer(false); drawerButton?.focus(); }
});
{
  const side = document.querySelector('#sidebar');
  const current = side?.querySelector('[aria-current="page"]');
  if (side && current) {
    const box = current.getBoundingClientRect();
    const frame = side.getBoundingClientRect();
    if (box.bottom > frame.bottom - 24 || box.top < frame.top) side.scrollTop += box.top - frame.top - side.clientHeight / 2;
  }
}

// ---- code copy ----
document.addEventListener('click', async (event) => {
  const button = event.target.closest('[data-copy]');
  const code = button?.closest('.codeblock')?.querySelector('pre code');
  if (!code) return;
  const text = [...code.querySelectorAll('.line')].map((line) => line.textContent).join('\n') || code.textContent;
  try { await navigator.clipboard.writeText(text); } catch {
    const range = document.createRange(); range.selectNodeContents(code);
    const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
    button.setAttribute('aria-label', 'Selected: press Ctrl+C to copy');
    return;
  }
  button.classList.add('copied'); button.setAttribute('aria-label', 'Copied');
  setTimeout(() => { button.classList.remove('copied'); button.setAttribute('aria-label', 'Copy code'); }, 1600);
});

// ---- glossary terms: one glossary, definitions follow the reading level ----
const glossary = new Map((site.data.glossary?.terms || []).filter((term) => TERM_ID_RE.test(term.id)).map((term) => [term.id, term]));
const pop = document.getElementById('term-pop');
let popFor = null;
let hideTimer = 0;
function showTerm(trigger) {
  const entry = glossary.get(trigger.dataset.termId);
  if (!entry || !pop) return;
  clearTimeout(hideTimer);
  pop.replaceChildren();
  const title = document.createElement('strong'); title.textContent = entry.term;
  const badge = document.createElement('span'); badge.className = 'term-level';
  badge.textContent = level.get() === 'expert' ? 'Expert' : 'Guided'; title.append(badge);
  const body = document.createElement('div'); body.textContent = level.get() === 'expert' ? entry.expert : entry.guided;
  const link = document.createElement('a'); link.className = 'term-pop-link'; link.href = `glossary.html#${entry.id}`;
  link.textContent = 'Open in glossary';
  pop.append(title, body, link);
  pop.hidden = false; popFor = trigger; trigger.setAttribute('aria-describedby', 'term-pop');
  const box = trigger.getBoundingClientRect(); const width = Math.min(340, innerWidth - 24);
  pop.style.left = `${Math.max(12, Math.min(box.left, innerWidth - width - 12))}px`;
  const height = pop.offsetHeight;
  pop.style.top = `${box.bottom + 8 + height > innerHeight - 8 ? Math.max(8, box.top - height - 8) : box.bottom + 8}px`;
  requestAnimationFrame(() => pop.classList.add('is-open'));
}
function hideTerm() {
  if (!pop || !popFor) return;
  pop.classList.remove('is-open'); popFor.removeAttribute('aria-describedby'); popFor = null;
  setTimeout(() => { if (!popFor) pop.hidden = true; }, 200);
}
const scheduleHide = () => { clearTimeout(hideTimer); hideTimer = setTimeout(hideTerm, 300); };
pop?.addEventListener('pointerenter', () => clearTimeout(hideTimer));
pop?.addEventListener('pointerleave', scheduleHide);
document.querySelectorAll('.term[data-term-id]').forEach((trigger) => {
  if (!glossary.has(trigger.dataset.termId)) return;
  trigger.removeAttribute('title');
  trigger.addEventListener('pointerenter', (event) => { if (event.pointerType === 'mouse') showTerm(trigger); });
  trigger.addEventListener('pointerleave', (event) => { if (event.pointerType === 'mouse') scheduleHide(); });
  trigger.addEventListener('focus', () => showTerm(trigger));
  trigger.addEventListener('blur', scheduleHide);
  trigger.addEventListener('click', (event) => { if (event.pointerType !== 'mouse') { if (popFor === trigger) hideTerm(); else showTerm(trigger); } });
});
addEventListener('keydown', (event) => { if (event.key === 'Escape') hideTerm(); });
addEventListener('scroll', hideTerm, { passive: true });
level.subscribe(() => { if (popFor) showTerm(popFor); });

// ---- table of contents scroll-spy ----
const tocLinks = [...document.querySelectorAll('[data-toc-link]')];
if (tocLinks.length) {
  const track = document.querySelector('.toc-track');
  const heads = tocLinks.map((link) => document.getElementById(decodeURIComponent(link.hash.slice(1)))).filter(Boolean);
  const mark = (link) => {
    tocLinks.forEach((candidate) => candidate.classList.toggle('is-active', candidate === link));
    if (!link || !track) return;
    track.style.setProperty('--toc-y', `${link.offsetTop}px`);
    track.style.setProperty('--toc-h', `${link.offsetHeight}px`);
    track.style.setProperty('--toc-o', '1');
  };
  const spy = () => {
    const line = (parseFloat(getComputedStyle(root).getPropertyValue('--header-h')) || 60) + 40;
    let current = null;
    for (const head of heads) {
      if (head.offsetParent === null) continue;
      if (head.getBoundingClientRect().top <= line) current = head; else break;
    }
    current ||= heads.find((head) => head.offsetParent !== null);
    if (innerHeight + scrollY >= root.scrollHeight - 4) current = [...heads].reverse().find((head) => head.offsetParent !== null) || current;
    mark(tocLinks.find((link) => current && link.hash === `#${current.id}`));
  };
  let frame = 0;
  addEventListener('scroll', () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(spy); }, { passive: true });
  level.subscribe(() => requestAnimationFrame(spy));
  spy();
}

// ---- search: synonym-aware, from a classic data script loaded on first use ----
const dialog = document.querySelector('[data-search-dialog]');
const input = document.querySelector('[data-search-input]');
const results = document.querySelector('[data-search-results]');
const searchNote = document.querySelector('[data-search-engine]');
const isMac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
if (!isMac) document.querySelectorAll('[data-mod-key]').forEach((key) => { key.textContent = 'Ctrl'; });
let indexPromise = null;
let selected = 0;
let hits = [];
function loadIndex() {
  if (site.data.search) return Promise.resolve(searchIndex(site.data.search));
  indexPromise ||= new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = document.querySelector('meta[name="kamerton-search"]')?.content || '';
    script.onload = () => { try { resolve(searchIndex(site.data.search)); } catch (error) { reject(error); } };
    script.onerror = () => reject(new Error('The search index did not load'));
    document.head.append(script);
  });
  return indexPromise;
}
const escapeText = (text) => String(text).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function renderHits(list, query) {
  hits = list; selected = 0;
  if (!list.length) {
    results.innerHTML = `<li class="search-empty">${query ? `No results for “${escapeText(query)}”` : 'Type to search pages, sections and glossary terms.'}</li>`;
    return;
  }
  results.innerHTML = list.map((hit, i) => `<li role="presentation"><a role="option" id="sr-${i}" href="${escapeText(hit.page.url)}" aria-selected="${i === 0}">`
    + `<span class="sr-title">${escapeText(hit.page.title)}</span><span class="sr-path">${escapeText(hit.page.section)}</span>`
    + (hit.matchedAlias ? `<span class="sr-synonym">matched “${escapeText(hit.matchedAlias)}”</span>` : '')
    + (hit.page.summary ? `<span class="sr-desc">${escapeText(hit.page.summary)}</span>` : '') + '</a></li>').join('');
}
function moveSelection(step) {
  if (!hits.length) return;
  selected = (selected + step + hits.length) % hits.length;
  results.querySelectorAll('[role="option"]').forEach((link, i) => link.setAttribute('aria-selected', String(i === selected)));
  results.querySelector(`#sr-${selected}`)?.scrollIntoView({ block: 'nearest' });
  input.setAttribute('aria-activedescendant', `sr-${selected}`);
}
let revision = 0;
async function runSearch(query) {
  const mine = ++revision;
  try {
    const pages = await loadIndex();
    if (mine !== revision) return;
    if (!query.trim()) {
      renderHits(pages.filter((page) => page.kind !== 'glossary').slice(0, 8).map((page) => ({ page, matchedAlias: null })), '');
      if (searchNote) searchNote.textContent = 'Pages';
      return;
    }
    renderHits(searchWithMatches(pages, query), query.trim());
    if (searchNote) searchNote.textContent = 'Pages and glossary, synonyms included';
  } catch (error) {
    results.innerHTML = `<li class="search-empty">Search is unavailable: ${escapeText(error.message)}</li>`;
  }
}
function openSearch() { if (!dialog) return; if (!dialog.open) dialog.showModal(); input.value = ''; runSearch(''); input.focus(); }
document.querySelectorAll('[data-search-open]').forEach((button) => button.addEventListener('click', openSearch));
addEventListener('keydown', (event) => {
  if ((event.key === 'k' || event.key === 'K') && (event.metaKey || event.ctrlKey)) { event.preventDefault(); if (dialog?.open) dialog.close(); else openSearch(); return; }
  const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || '') || document.activeElement?.isContentEditable;
  if (event.key === '/' && !dialog?.open && !typing) { event.preventDefault(); openSearch(); }
});
input?.addEventListener('input', () => runSearch(input.value));
input?.addEventListener('keydown', (event) => {
  if (event.key === 'ArrowDown') { event.preventDefault(); moveSelection(1); }
  else if (event.key === 'ArrowUp') { event.preventDefault(); moveSelection(-1); }
  else if (event.key === 'Enter') {
    const link = results.querySelector(`#sr-${selected}`);
    if (link) { event.preventDefault(); dialog.close(); location.href = link.href; }
  }
});
dialog?.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });

// ---- glossary page filter (synonyms count as matches) ----
{
  const field = document.querySelector('[data-glossary-search]');
  const buttons = [...document.querySelectorAll('[data-glossary-category]')];
  const cards = [...document.querySelectorAll('[data-glossary-card]')];
  const groups = [...document.querySelectorAll('[data-glossary-group]')];
  const count = document.querySelector('[data-glossary-count]');
  const empty = document.querySelector('[data-glossary-empty]');
  let category = 'all';
  const apply = () => {
    const query = field.value;
    const words = normalizeSearchText(query).split(' ').filter(Boolean);
    let visible = 0;
    for (const card of cards) {
      const entry = glossary.get(card.dataset.termId);
      const aliases = entry ? [...(entry.synonyms || []), ...(entry.abbreviations || [])] : [];
      const haystack = normalizeSearchText(entry ? `${entry.term} ${aliases.join(' ')} ${entry.guided} ${entry.expert}` : card.textContent);
      const shown = (category === 'all' || card.dataset.category === category) && words.every((word) => haystack.includes(word));
      card.hidden = !shown;
      if (shown) visible += 1;
      const badge = card.querySelector('[data-glossary-match]');
      const alias = shown && entry && words.length ? findMatchedAlias(entry.term, aliases, normalizeSearchText(query), words).alias : null;
      if (badge) { badge.hidden = !alias; badge.textContent = alias ? `Matched synonym: ${alias}` : ''; }
    }
    groups.forEach((group) => { group.hidden = ![...group.querySelectorAll('[data-glossary-card]')].some((card) => !card.hidden); });
    if (count) count.textContent = `Showing ${visible} of ${cards.length} terms`;
    if (empty) empty.hidden = visible > 0;
  };
  if (field) {
    field.addEventListener('input', apply);
    buttons.forEach((button) => button.addEventListener('click', () => {
      category = button.dataset.glossaryCategory || 'all';
      buttons.forEach((other) => { other.classList.toggle('is-active', other === button); other.setAttribute('aria-pressed', String(other === button)); });
      apply();
    }));
    apply();
  }
}

// ---- figures and labs, bundled into this page's own script ----
const context = {
  get level() { return level.get(); },
  onLevelChange: (listener) => level.subscribe(listener),
  get theme() { return theme.get(); },
  onThemeChange: (listener) => theme.subscribe(listener),
  get reducedMotion() { return motionQuery.matches; },
  data: (name) => (name in site.data ? Promise.resolve(site.data[name]) : Promise.reject(new Error(`data ${name} is not bundled with this page`))),
};
motionQuery.addEventListener('change', () => theme.set(theme.get()));
document.querySelectorAll('.figure-stage[data-figure]').forEach(async (stage) => {
  const mount = site.figures[stage.dataset.figure];
  try {
    if (!mount) throw new Error('figure script is not bundled with this page');
    await mount(stage, context);
    stage.classList.add('is-mounted');
  } catch (error) {
    console.error(`figure ${stage.dataset.figure}:`, error);
    if (!stage.childElementCount) stage.classList.add('is-error');
  }
});
if (document.querySelector('[data-lab]')) {
  Promise.resolve().then(() => {
    if (!site.labs) throw new Error('the interactive module is not bundled with this page');
    return site.labs(site.data);
  }).catch((error) => {
    for (const stage of document.querySelectorAll('[data-lab]')) {
      stage.dataset.status = 'error';
      stage.querySelector('[data-lab-output]').textContent = `Interactive module unavailable: ${error.message}`;
    }
  });
}

// ---- smoother navigation over http(s): prefetch a page when its link is pointed at ----
if (location.protocol.startsWith('http')) {
  const fetched = new Set();
  const prefetch = (event) => {
    const link = event.target.closest?.('a[href$=".html"], a[href*=".html#"]');
    if (!link || link.origin !== location.origin || fetched.has(link.pathname)) return;
    fetched.add(link.pathname);
    const hint = document.createElement('link'); hint.rel = 'prefetch'; hint.href = link.pathname;
    document.head.append(hint);
  };
  document.addEventListener('pointerover', prefetch, { passive: true });
  document.addEventListener('focusin', prefetch);
}
