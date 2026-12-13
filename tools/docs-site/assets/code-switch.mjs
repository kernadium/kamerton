// Site-wide language and engine code switch.
// Pure resolution helpers are exported for node --test; initCodeSwitch wires the DOM.

export const LANG_KEY = 'kamerton-docs-lang';
export const ENGINE_KEY = 'kamerton-docs-engine';

const LANG_ALIASES = {
  py: 'python',
  python: 'python',
  cs: 'csharp',
  'c#': 'csharp',
  csharp: 'csharp',
  dotnet: 'csharp',
  '.net': 'csharp',
  rs: 'rust',
  rust: 'rust',
  'c++': 'cpp',
  cpp: 'cpp',
  cxx: 'cpp',
  jl: 'julia',
  julia: 'julia',
  mo: 'mojo',
  mojo: 'mojo',
};

const CLOSEST_LANGUAGES = {
  python: ['julia', 'mojo', 'csharp', 'rust', 'cpp'],
  julia: ['python', 'mojo', 'rust', 'cpp', 'csharp'],
  mojo: ['python', 'cpp', 'rust', 'julia', 'csharp'],
  csharp: ['rust', 'cpp', 'python', 'julia', 'mojo'],
  rust: ['cpp', 'csharp', 'mojo', 'python', 'julia'],
  cpp: ['rust', 'mojo', 'csharp', 'python', 'julia'],
};

export function normalizeLang(raw, catalog) {
  if (typeof raw !== 'string') return null;
  const cleaned = raw.trim().toLowerCase();
  const mapped = LANG_ALIASES[cleaned] || cleaned;
  const languages = catalog?.languages || [];
  return languages.some((item) => item.id === mapped) ? mapped : null;
}

export function normalizeEngine(raw, catalog) {
  if (typeof raw !== 'string') return null;
  const cleaned = raw.trim().toLowerCase();
  return catalog?.engines && cleaned in catalog.engines ? cleaned : null;
}

export function defaultEngineForLang(lang, catalog) {
  const group = (catalog?.languages || []).find((item) => item.id === lang);
  return group?.engines?.[0]?.id || catalog?.default_engine || '';
}

export function languageLabel(lang, catalog) {
  const group = (catalog?.languages || []).find((item) => item.id === lang);
  return group?.label || lang;
}

export function engineLabel(engineId, catalog) {
  return catalog?.engines?.[engineId]?.label || engineId;
}

export function resolvePreference(
  { storedLang = null, storedEngine = null, queryLang = null, queryEngine = null } = {},
  catalog,
) {
  const validQueryLang = normalizeLang(queryLang, catalog);
  const validQueryEngine = normalizeEngine(queryEngine, catalog);
  const validStoredLang = normalizeLang(storedLang, catalog);
  const validStoredEngine = normalizeEngine(storedEngine, catalog);

  if (validQueryEngine) {
    const engineLang = catalog.engines[validQueryEngine].lang;
    if (!validQueryLang || validQueryLang === engineLang) {
      return { lang: engineLang, engine: validQueryEngine };
    }
    return { lang: validQueryLang, engine: defaultEngineForLang(validQueryLang, catalog) };
  }
  if (validQueryLang) {
    if (validStoredEngine && catalog.engines[validStoredEngine].lang === validQueryLang) {
      return { lang: validQueryLang, engine: validStoredEngine };
    }
    return { lang: validQueryLang, engine: defaultEngineForLang(validQueryLang, catalog) };
  }
  if (validStoredEngine) {
    const engineLang = catalog.engines[validStoredEngine].lang;
    if (!validStoredLang || validStoredLang === engineLang) {
      return { lang: engineLang, engine: validStoredEngine };
    }
  }
  const lang = validStoredLang || catalog?.default_lang || 'python';
  return { lang, engine: defaultEngineForLang(lang, catalog) };
}

function variantMatchesEngine(variant, engineId) {
  if (!engineId || variant.reference) return false;
  if (variant.engine && variant.engine === engineId) return true;
  if (Array.isArray(variant.engines) && variant.engines.includes(engineId)) return true;
  return false;
}

function variantLabel(variant, catalog) {
  if (variant.engineLabel) return variant.engineLabel;
  if (variant.engine) return engineLabel(variant.engine, catalog);
  return variant.langLabel || languageLabel(variant.lang, catalog);
}

export function resolveCodeVariant(variants, preference, catalog) {
  if (!Array.isArray(variants) || !variants.length) {
    return { variant: null, fallbackNotice: null, quietNotice: null };
  }
  const wantedLang = preference?.lang || catalog?.default_lang || 'python';
  const wantedEngine = preference?.engine || '';

  const exactEngine = variants.find((item) => variantMatchesEngine(item, wantedEngine));
  if (exactEngine) {
    return { variant: exactEngine, fallbackNotice: null, quietNotice: null };
  }

  const sameLang = variants.filter((item) => item.lang === wantedLang);
  if (sameLang.length) {
    const nonRef = sameLang.filter((item) => !item.reference);
    const chosen = nonRef[0] || sameLang[0];
    if (!wantedEngine && !chosen.reference) {
      return { variant: chosen, fallbackNotice: null, quietNotice: null };
    }
    const askedLabel = wantedEngine ? engineLabel(wantedEngine, catalog) : languageLabel(wantedLang, catalog);
    const shownLabel = variantLabel(chosen, catalog);
    return {
      variant: chosen,
      fallbackNotice: `No ${askedLabel} version for this example — showing ${shownLabel}.`,
      quietNotice: `Shown in ${shownLabel}.`,
    };
  }

  const order = CLOSEST_LANGUAGES[wantedLang] || [];
  let closest = variants[0];
  for (const candidateLang of order) {
    const hit = variants.find((item) => item.lang === candidateLang);
    if (hit) {
      closest = hit;
      break;
    }
  }
  const askedLangLabel = languageLabel(wantedLang, catalog);
  const shownLabel = variantLabel(closest, catalog);
  return {
    variant: closest,
    fallbackNotice: `No ${askedLangLabel} version for this example — showing ${shownLabel}.`,
    quietNotice: `Shown in ${shownLabel}.`,
  };
}

export function buildShareUrl(href, preference) {
  const url = new URL(href);
  if (preference?.lang) url.searchParams.set('lang', preference.lang);
  if (preference?.engine) url.searchParams.set('engine', preference.engine);
  return url.toString();
}

function readPanels(container) {
  return [...container.querySelectorAll(':scope > [data-code-panel]')].map((element) => ({
    element,
    lang: element.dataset.lang || '',
    langLabel: element.dataset.langLabel || '',
    engine: element.dataset.engine || '',
    engineLabel: element.dataset.engineLabel || '',
    engines: (element.dataset.engines || '').split(',').filter(Boolean),
    reference: element.dataset.reference === 'true',
  }));
}

function bindRovingGroup(groupElement, getItems, onActivate) {
  if (!groupElement) return;
  groupElement.addEventListener('keydown', (event) => {
    const items = getItems();
    if (items.length < 2) return;
    const index = items.indexOf(event.target);
    if (index < 0) return;
    let nextIndex = -1;
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      nextIndex = (index + 1) % items.length;
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      nextIndex = (index - 1 + items.length) % items.length;
    } else if (event.key === 'Home') {
      nextIndex = 0;
    } else if (event.key === 'End') {
      nextIndex = items.length - 1;
    }
    if (nextIndex < 0) return;
    event.preventDefault?.();
    const target = items[nextIndex];
    onActivate(target);
    target.focus?.();
  });
}

function setupInlineControls(container, panels, doc, onSelect) {
  const host = container.querySelector(':scope > [data-cs-controls]');
  if (!host || panels.length < 2) return () => {};
  const concept = container.dataset?.concept || 'block';
  const list = doc.createElement('div');
  list.className = 'cs-tabs';
  list.setAttribute('role', 'tablist');
  list.setAttribute('aria-label', 'Example variants');
  const buttons = panels.map((panel, index) => {
    const panelId = panel.element.id || `cs-${concept}-${index}`;
    const tabId = `cs-tab-${concept}-${index}`;
    panel.element.id = panelId;
    panel.element.setAttribute('role', 'tabpanel');
    panel.element.setAttribute('aria-labelledby', tabId);
    const button = doc.createElement('button');
    button.type = 'button';
    button.id = tabId;
    button.setAttribute('role', 'tab');
    button.setAttribute('aria-controls', panelId);
    button.textContent = panel.engineLabel || panel.langLabel || panel.lang;
    button.dataset.lang = panel.lang;
    button.dataset.engine = panel.engine;
    button.addEventListener('click', () => {
      onSelect(panel);
    });
    list.append(button);
    return { button, panel };
  });
  bindRovingGroup(
    list,
    () => buttons.map((entry) => entry.button),
    (target) => {
      const hit = buttons.find((entry) => entry.button === target);
      if (!hit) return;
      onSelect(hit.panel);
    },
  );
  host.replaceChildren(list);
  return (activePanel) => {
    for (const entry of buttons) {
      const active = entry.panel === activePanel;
      entry.button.setAttribute('aria-selected', String(active));
      entry.button.tabIndex = active ? 0 : -1;
    }
  };
}

export function initCodeSwitch({ root, document, window, store, catalog }) {
  if (!catalog || !Array.isArray(catalog.languages) || !catalog.languages.length) {
    return null;
  }
  const params = new URLSearchParams(window.location?.search || '');
  const storedLang = store.get(LANG_KEY);
  const storedEngine = store.get(ENGINE_KEY);
  const queryLang = params.get('lang');
  const queryEngine = params.get('engine');
  let hasExplicitChoice = Boolean(
    normalizeLang(queryLang, catalog) ||
      normalizeEngine(queryEngine, catalog) ||
      normalizeLang(storedLang, catalog) ||
      normalizeEngine(storedEngine, catalog),
  );
  const rememberedByLang = new Map();
  let current = resolvePreference(
    { storedLang, storedEngine, queryLang, queryEngine },
    catalog,
  );
  rememberedByLang.set(current.lang, current.engine);

  const menu = document.querySelector('[data-code-switch-menu]');
  const toggle = menu?.querySelector('[data-code-switch-toggle]');
  const panel = menu?.querySelector('[data-code-switch-panel]');
  const fullLabel = menu?.querySelector('[data-code-switch-label]');
  const shortLabel = menu?.querySelector('[data-code-switch-short]');
  const langGroup = menu?.querySelector('[data-code-lang-group]');
  const engineGroup = menu?.querySelector('[data-code-engine-group]');
  const langButtons = menu ? [...menu.querySelectorAll('[data-code-lang-choice]')] : [];
  const engineButtons = menu ? [...menu.querySelectorAll('[data-code-engine-choice]')] : [];

  const switchBlocks = [...document.querySelectorAll('[data-code-switch]')].map((container) => {
    const panels = readPanels(container);
    const notice = container.querySelector(':scope > [data-code-fallback]');
    const block = { container, panels, notice, updateTabs: () => {}, localOverride: null };
    block.updateTabs = setupInlineControls(container, panels, document, (chosenPanel) => {
      if (chosenPanel.reference) {
        block.localOverride = chosenPanel;
        paintSingleSwitchBlock(block);
        return;
      }
      block.localOverride = null;
      const targetEngine = chosenPanel.engine || chosenPanel.engines[0] || '';
      apply({ lang: chosenPanel.lang, engine: targetEngine }, true);
    });
    container.classList.add('is-ready');
    return block;
  });

  const singleBlocks = [...document.querySelectorAll('figure.codeblock[data-engine]')].map(
    (figure) => {
      let notice = figure.querySelector(':scope > [data-code-fallback]');
      if (!notice) {
        notice = document.createElement('p');
        notice.className = 'code-fallback code-fallback-inline';
        notice.setAttribute('role', 'status');
        notice.dataset.codeFallback = '';
        notice.hidden = true;
        figure.prepend(notice);
      }
      return {
        figure,
        notice,
        variant: {
          lang: figure.dataset.lang || '',
          langLabel: languageLabel(figure.dataset.lang || '', catalog),
          engine: figure.dataset.engine || '',
          engineLabel:
            figure.dataset.engineLabel || engineLabel(figure.dataset.engine || '', catalog),
          engines: figure.dataset.engine ? [figure.dataset.engine] : [],
          reference: false,
        },
      };
    },
  );

  function setMenuOpen(open) {
    if (!panel || !toggle) return;
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    if (open) {
      const activeLang = langButtons.find((button) => button.dataset.codeLangChoice === current.lang);
      (activeLang || langButtons[0])?.focus?.();
    }
  }

  function paintHeader() {
    const group = catalog.languages.find((item) => item.id === current.lang);
    const engName = engineLabel(current.engine, catalog);
    const langName = group?.label || current.lang;
    const displayName = group && group.engines.length > 1 ? engName : langName;
    if (fullLabel) {
      fullLabel.textContent = displayName;
    }
    if (shortLabel) {
      shortLabel.textContent = group?.short || langName;
    }
    toggle?.setAttribute('aria-label', `Code language and engine: ${displayName}`);
    for (const button of langButtons) {
      const on = button.dataset.codeLangChoice === current.lang;
      button.setAttribute('aria-checked', String(on));
      button.tabIndex = on ? 0 : -1;
    }
    for (const button of engineButtons) {
      const inLang = button.dataset.engineLang === current.lang;
      const on = button.dataset.codeEngineChoice === current.engine;
      button.hidden = !inLang;
      button.setAttribute('aria-checked', String(on));
      button.tabIndex = inLang && on ? 0 : -1;
    }
  }

  function applyNotice(notice, fallbackNotice, quietNotice) {
    if (!notice) return;
    const message = hasExplicitChoice ? fallbackNotice : quietNotice;
    notice.hidden = !message;
    notice.textContent = message || '';
    notice.classList?.toggle?.('is-quiet', Boolean(message && !hasExplicitChoice));
  }

  function paintSingleSwitchBlock(block) {
    const resolved = block.localOverride
      ? { variant: block.localOverride, fallbackNotice: null, quietNotice: null }
      : resolveCodeVariant(block.panels, current, catalog);
    for (const item of block.panels) {
      item.element.hidden = item !== resolved.variant;
    }
    applyNotice(block.notice, resolved.fallbackNotice, resolved.quietNotice);
    block.updateTabs(resolved.variant);
  }

  function paintBlocks() {
    for (const block of switchBlocks) {
      block.localOverride = null;
      paintSingleSwitchBlock(block);
    }
    for (const single of singleBlocks) {
      const { fallbackNotice, quietNotice } = resolveCodeVariant([single.variant], current, catalog);
      applyNotice(single.notice, fallbackNotice, quietNotice);
    }
  }

  function apply(next, persist) {
    if (persist) {
      hasExplicitChoice = true;
    }
    const resolvedLang = normalizeLang(next?.lang, catalog) || current.lang;
    let resolvedEngine = normalizeEngine(next?.engine, catalog);
    if (!resolvedEngine || catalog.engines[resolvedEngine].lang !== resolvedLang) {
      const remembered = rememberedByLang.get(resolvedLang);
      resolvedEngine =
        remembered && catalog.engines[remembered]?.lang === resolvedLang
          ? remembered
          : defaultEngineForLang(resolvedLang, catalog);
    }
    current = { lang: resolvedLang, engine: resolvedEngine };
    rememberedByLang.set(current.lang, current.engine);
    root.dataset.codeLang = current.lang;
    root.dataset.codeEngine = current.engine;
    if (persist) {
      store.set(LANG_KEY, current.lang);
      store.set(ENGINE_KEY, current.engine);
      try {
        const nextUrl = buildShareUrl(window.location.href, current);
        if (nextUrl !== window.location.href) {
          window.history.replaceState(window.history.state, '', nextUrl);
        }
      } catch {
        /* file pages may refuse replaceState */
      }
    }
    paintHeader();
    paintBlocks();
    if (typeof CustomEvent === 'function') {
      document.dispatchEvent(new CustomEvent('kamerton:code-change', { detail: { ...current } }));
    }
  }

  toggle?.addEventListener('click', () => setMenuOpen(panel?.hidden));
  bindRovingGroup(
    langGroup,
    () => langButtons.filter((button) => !button.hidden),
    (target) => {
      const chosenLang = target.dataset.codeLangChoice;
      apply({ lang: chosenLang, engine: rememberedByLang.get(chosenLang) || '' }, true);
    },
  );
  bindRovingGroup(
    engineGroup,
    () => engineButtons.filter((button) => !button.hidden),
    (target) => {
      apply({ lang: target.dataset.engineLang, engine: target.dataset.codeEngineChoice }, true);
    },
  );
  menu?.addEventListener('click', (event) => {
    const langBtn = event.target.closest?.('[data-code-lang-choice]');
    if (langBtn) {
      const chosenLang = langBtn.dataset.codeLangChoice;
      apply({ lang: chosenLang, engine: rememberedByLang.get(chosenLang) || '' }, true);
      return;
    }
    const engBtn = event.target.closest?.('[data-code-engine-choice]');
    if (engBtn) {
      const chosenEngine = engBtn.dataset.codeEngineChoice;
      apply({ lang: engBtn.dataset.engineLang, engine: chosenEngine }, true);
      setMenuOpen(false);
    }
  });
  document.addEventListener('click', (event) => {
    if (panel && !panel.hidden && menu && !menu.contains(event.target)) {
      setMenuOpen(false);
    }
  });
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && panel && !panel.hidden) {
      setMenuOpen(false);
      toggle?.focus();
    }
  });

  apply(current, false);
  return {
    get: () => ({ ...current }),
    set: (next) => apply(next, true),
  };
}
