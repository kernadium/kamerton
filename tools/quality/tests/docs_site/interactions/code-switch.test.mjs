import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import {
  buildShareUrl,
  ENGINE_KEY,
  initCodeSwitch,
  LANG_KEY,
  normalizeLang,
  resolveCodeVariant,
  resolvePreference,
} from '../../../../docs-site/assets/code-switch.mjs';

const initScript = readFileSync(new URL('../../../../docs-site/assets/init.js', import.meta.url), 'utf8');

const SAMPLE_CATALOG = {
  schema: 'kamerton.docs-code-catalog/v1',
  default_lang: 'python',
  default_engine: 'python_iree',
  languages: [
    {
      id: 'python',
      label: 'Python',
      short: 'Py',
      family: 'Python',
      engines: [
        { id: 'python_iree', label: 'Python IREE', slug: 'engine-python-iree' },
        { id: 'python_jax', label: 'Python JAX', slug: 'engine-python-jax' },
        { id: 'python_triton', label: 'Python Triton', slug: 'engine-python-triton' },
      ],
    },
    {
      id: 'csharp',
      label: 'C#',
      short: 'C#',
      family: '.NET',
      engines: [
        { id: 'dotnet_educational', label: '.NET educational', slug: 'engine-dotnet-educational' },
        { id: 'dotnet_optimized', label: '.NET optimized', slug: 'engine-dotnet-optimized' },
      ],
    },
    {
      id: 'rust',
      label: 'Rust',
      short: 'Rs',
      family: 'Rust',
      engines: [
        { id: 'rust_educational', label: 'Rust educational', slug: 'engine-rust-educational' },
        { id: 'rust_cubecl', label: 'Rust CubeCL', slug: 'engine-rust-cubecl' },
      ],
    },
    {
      id: 'cpp',
      label: 'C++',
      short: 'C++',
      family: 'C++',
      engines: [
        { id: 'cpp_hip', label: 'C++ HIP', slug: 'engine-cpp-hip' },
        { id: 'cpp_kokkos', label: 'C++ Kokkos', slug: 'engine-cpp-kokkos' },
      ],
    },
    {
      id: 'julia',
      label: 'Julia',
      short: 'Jl',
      family: 'Julia',
      engines: [
        { id: 'julia', label: 'Julia', slug: 'engine-julia' },
      ],
    },
    {
      id: 'mojo',
      label: 'Mojo',
      short: 'Mo',
      family: 'Mojo',
      engines: [{ id: 'mojo', label: 'Mojo', slug: 'engine-mojo' }],
    },
  ],
  engines: {
    python_iree: { id: 'python_iree', label: 'Python IREE', lang: 'python', lang_label: 'Python' },
    python_jax: { id: 'python_jax', label: 'Python JAX', lang: 'python', lang_label: 'Python' },
    python_triton: { id: 'python_triton', label: 'Python Triton', lang: 'python', lang_label: 'Python' },
    dotnet_educational: { id: 'dotnet_educational', label: '.NET educational', lang: 'csharp', lang_label: 'C#' },
    dotnet_optimized: { id: 'dotnet_optimized', label: '.NET optimized', lang: 'csharp', lang_label: 'C#' },
    rust_educational: { id: 'rust_educational', label: 'Rust educational', lang: 'rust', lang_label: 'Rust' },
    rust_cubecl: { id: 'rust_cubecl', label: 'Rust CubeCL', lang: 'rust', lang_label: 'Rust' },
    cpp_hip: { id: 'cpp_hip', label: 'C++ HIP', lang: 'cpp', lang_label: 'C++' },
    cpp_kokkos: { id: 'cpp_kokkos', label: 'C++ Kokkos', lang: 'cpp', lang_label: 'C++' },
    julia: { id: 'julia', label: 'Julia', lang: 'julia', lang_label: 'Julia' },
    mojo: { id: 'mojo', label: 'Mojo', lang: 'mojo', lang_label: 'Mojo' },
  },
};

function firstPaint({ stored = {}, search = '', storageFails = false } = {}) {
  const attributes = new Map();
  const root = {
    classList: { add: () => {} },
    setAttribute: (name, value) => attributes.set(name, String(value)),
  };
  const localStorage = {
    getItem(key) {
      if (storageFails) throw new Error('storage is blocked');
      return key in stored ? stored[key] : null;
    },
  };
  const window = {};
  vm.runInNewContext(initScript, {
    document: { documentElement: root },
    localStorage,
    location: { search },
    URLSearchParams,
    window,
  });
  return Object.fromEntries(attributes);
}

test('should apply stored code language and engine before first paint', () => {
  // Given: a returning reader whose preferred language and engine are stored.
  const attrs = firstPaint({
    stored: { [LANG_KEY]: 'rust', [ENGINE_KEY]: 'rust_cubecl' },
  });
  // Then: both attributes are applied on the root element before first paint.
  assert.equal(attrs['data-code-lang'], 'rust');
  assert.equal(attrs['data-code-engine'], 'rust_cubecl');
});

test('should let shared URL lang and engine parameters override stored choices before paint', () => {
  // Given: stored Rust preference and a shared link selecting C++ HIP.
  const attrs = firstPaint({
    stored: { [LANG_KEY]: 'rust', [ENGINE_KEY]: 'rust_cubecl' },
    search: '?lang=cpp&engine=cpp_hip',
  });
  // Then: the URL parameters win.
  assert.equal(attrs['data-code-lang'], 'cpp');
  assert.equal(attrs['data-code-engine'], 'cpp_hip');
});

test('should reject unsafe query parameters in first-paint code state', () => {
  // Given: hostile query parameter values.
  const attrs = firstPaint({
    search: '?lang=<script>&engine=bad;value',
  });
  // Then: neither unsafe value is placed on the root element.
  assert.equal(attrs['data-code-lang'], undefined);
  assert.equal(attrs['data-code-engine'], undefined);
});

test('should normalize aliased lang and uppercase engine query parameters before paint', () => {
  // Given: aliased language spellings and uppercase engine identifiers in the URL.
  const csharpAttrs = firstPaint({ search: '?lang=C%23&engine=DOTNET_OPTIMIZED' });
  const cppAttrs = firstPaint({ search: '?lang=c%2B%2B&engine=CPP_HIP' });
  const pyAttrs = firstPaint({ search: '?lang=py&engine=PYTHON_JAX' });
  const unknownAttrs = firstPaint({ search: '?lang=haskell&engine=CPP_HIP' });
  // Then: canonical lowercase catalog attributes are written before first paint.
  assert.equal(csharpAttrs['data-code-lang'], 'csharp');
  assert.equal(csharpAttrs['data-code-engine'], 'dotnet_optimized');
  assert.equal(cppAttrs['data-code-lang'], 'cpp');
  assert.equal(cppAttrs['data-code-engine'], 'cpp_hip');
  assert.equal(pyAttrs['data-code-lang'], 'python');
  assert.equal(pyAttrs['data-code-engine'], 'python_jax');
  assert.equal(unknownAttrs['data-code-lang'], undefined);
  assert.equal(unknownAttrs['data-code-engine'], 'cpp_hip');
});

test('should normalize language aliases against the active catalog', () => {
  // Given / When / Then: common spellings map to catalog ids and unknown ones return null.
  assert.equal(normalizeLang('C#', SAMPLE_CATALOG), 'csharp');
  assert.equal(normalizeLang('.NET', SAMPLE_CATALOG), 'csharp');
  assert.equal(normalizeLang('C++', SAMPLE_CATALOG), 'cpp');
  assert.equal(normalizeLang('py', SAMPLE_CATALOG), 'python');
  assert.equal(normalizeLang('haskell', SAMPLE_CATALOG), null);
});

test('should resolve preference from URL over storage and align language to explicit engine', () => {
  // Given: a stored Python preference and a shared link naming only ?engine=cpp_kokkos.
  const fromEngineLink = resolvePreference(
    { storedLang: 'python', storedEngine: 'python_jax', queryEngine: 'cpp_kokkos' },
    SAMPLE_CATALOG,
  );
  // When: a link overrides only ?lang=rust while storage still points at python_jax.
  const fromLangLink = resolvePreference(
    { storedLang: 'python', storedEngine: 'python_jax', queryLang: 'rust' },
    SAMPLE_CATALOG,
  );
  // Then: language and engine stay consistent with the catalog.
  assert.deepEqual(fromEngineLink, { lang: 'cpp', engine: 'cpp_kokkos' });
  assert.deepEqual(fromLangLink, { lang: 'rust', engine: 'rust_educational' });
});

test('should select exact, shared, sibling-engine fallback and missing-language fallback cleanly', () => {
  // Given: a concept with Python shared, C++ HIP, and Rust CubeCL variants (no Julia or C++ Kokkos).
  const variants = [
    { lang: 'python', langLabel: 'Python', engine: '', engineLabel: 'Python (shared)', engines: ['python_iree', 'python_jax', 'python_triton'] },
    { lang: 'cpp', langLabel: 'C++', engine: 'cpp_hip', engineLabel: 'C++ HIP', engines: ['cpp_hip'] },
    { lang: 'rust', langLabel: 'Rust', engine: 'rust_cubecl', engineLabel: 'Rust CubeCL', engines: ['rust_cubecl'] },
  ];
  // When: resolved for exact engine, shared engine, missing sibling engine, and missing language.
  const exact = resolveCodeVariant(variants, { lang: 'cpp', engine: 'cpp_hip' }, SAMPLE_CATALOG);
  const shared = resolveCodeVariant(variants, { lang: 'python', engine: 'python_jax' }, SAMPLE_CATALOG);
  const siblingFallback = resolveCodeVariant(variants, { lang: 'cpp', engine: 'cpp_kokkos' }, SAMPLE_CATALOG);
  const langFallback = resolveCodeVariant(variants, { lang: 'julia', engine: 'julia' }, SAMPLE_CATALOG);
  const mojoFallback = resolveCodeVariant([variants[1]], { lang: 'mojo', engine: 'mojo' }, SAMPLE_CATALOG);
  // Then: exact and shared matches have no notice; missing engine/language show plain-English notices.
  assert.equal(exact.variant, variants[1]);
  assert.equal(exact.fallbackNotice, null);
  assert.equal(shared.variant, variants[0]);
  assert.equal(shared.fallbackNotice, null);
  assert.equal(siblingFallback.variant, variants[1]);
  assert.equal(siblingFallback.fallbackNotice, 'No C++ Kokkos version for this example — showing C++ HIP.');
  assert.equal(langFallback.variant, variants[0]);
  assert.equal(langFallback.fallbackNotice, 'No Julia version for this example — showing Python (shared).');
  assert.equal(mojoFallback.variant, variants[1]);
  assert.equal(mojoFallback.fallbackNotice, 'No Mojo version for this example — showing C++ HIP.');
});

test('should round-trip lang and engine into shared URLs while preserving level and anchor', () => {
  // Given: a page URL with an existing reading level and heading fragment.
  const updated = buildShareUrl(
    'https://docs.example.invalid/how-one-block-works.html?level=expert#swiglu',
    { lang: 'rust', engine: 'rust_cubecl' },
  );
  // When: parsed back as URLSearchParams.
  const parsed = new URL(updated);
  const restored = resolvePreference(
    { queryLang: parsed.searchParams.get('lang'), queryEngine: parsed.searchParams.get('engine') },
    SAMPLE_CATALOG,
  );
  // Then: level and hash remain intact and preference round-trips identically.
  assert.equal(parsed.searchParams.get('level'), 'expert');
  assert.equal(parsed.hash, '#swiglu');
  assert.deepEqual(restored, { lang: 'rust', engine: 'rust_cubecl' });
});

test('should persist selections, update URL and show fallback notices across blocks in DOM', () => {
  // Given: a minimal DOM with a multi-variant switch block and a single-engine C++ HIP block.
  const makeNode = (dataset = {}) => {
    const listeners = new Map();
    const attrs = new Map();
    const classes = new Set();
    return {
      dataset,
      hidden: false,
      textContent: '',
      tabIndex: 0,
      children: [],
      className: '',
      classList: { add: (name) => classes.add(name), has: (name) => classes.has(name) },
      setAttribute: (name, value) => attrs.set(name, String(value)),
      getAttribute: (name) => attrs.get(name),
      addEventListener: (type, fn) => listeners.set(type, fn),
      prepend(child) { this.children.unshift(child); },
      append(...nodes) { this.children.push(...nodes); },
      replaceChildren(...nodes) { this.children = [...nodes]; },
      querySelector: () => null,
      querySelectorAll: () => [],
    };
  };

  const pyPanel = makeNode({
    lang: 'python',
    langLabel: 'Python',
    engine: 'python_jax',
    engineLabel: 'Python JAX',
    engines: 'python_jax',
  });
  const rustPanel = makeNode({
    lang: 'rust',
    langLabel: 'Rust',
    engine: 'rust_cubecl',
    engineLabel: 'Rust CubeCL',
    engines: 'rust_cubecl',
  });
  const switchNotice = makeNode();
  const controlsHost = makeNode();
  const switchBlock = makeNode();
  switchBlock.querySelectorAll = (selector) => (selector === ':scope > [data-code-panel]' ? [pyPanel, rustPanel] : []);
  switchBlock.querySelector = (selector) => {
    if (selector === ':scope > [data-code-fallback]') return switchNotice;
    if (selector === ':scope > [data-cs-controls]') return controlsHost;
    return null;
  };

  const hipSingle = makeNode({ lang: 'cpp', engine: 'cpp_hip', engineLabel: 'C++ HIP' });
  const root = { dataset: {} };
  const stored = new Map();
  let replacedUrl = null;
  const fakeWindow = {
    location: { href: 'https://docs.example.invalid/page.html', search: '' },
    history: {
      state: null,
      replaceState(_state, _title, nextUrl) {
        replacedUrl = String(nextUrl);
        fakeWindow.location.href = replacedUrl;
      },
    },
    addEventListener: () => {},
  };
  const fakeDocument = {
    createElement: () => makeNode(),
    addEventListener: () => {},
    dispatchEvent: () => {},
    querySelector: () => null,
    querySelectorAll: (selector) => {
      if (selector === '[data-code-switch]') return [switchBlock];
      if (selector === 'figure.codeblock[data-engine]') return [hipSingle];
      return [];
    },
  };
  const store = {
    get: (key) => (stored.has(key) ? stored.get(key) : null),
    set: (key, value) => stored.set(key, value),
  };

  // When: initialized and switched to Rust CubeCL, then to Julia.
  const controller = initCodeSwitch({
    root,
    document: fakeDocument,
    window: fakeWindow,
    store,
    catalog: SAMPLE_CATALOG,
  });
  controller.set({ lang: 'rust', engine: 'rust_cubecl' });
  const afterRust = {
    pyHidden: pyPanel.hidden,
    rustHidden: rustPanel.hidden,
    switchNoticeHidden: switchNotice.hidden,
    hipNotice: hipSingle.children[0].textContent,
    storedLang: stored.get(LANG_KEY),
    storedEngine: stored.get(ENGINE_KEY),
    url: replacedUrl,
  };
  controller.set({ lang: 'julia', engine: 'julia' });
  const afterJulia = {
    pyHidden: pyPanel.hidden,
    switchNoticeHidden: switchNotice.hidden,
    switchNoticeText: switchNotice.textContent,
  };

  // Then: switching updates panels, persists to localStorage, syncs URL, and renders fallback notices.
  assert.equal(afterRust.pyHidden, true);
  assert.equal(afterRust.rustHidden, false);
  assert.equal(afterRust.switchNoticeHidden, true);
  assert.equal(afterRust.hipNotice, 'No Rust version for this example — showing C++ HIP.');
  assert.equal(afterRust.storedLang, 'rust');
  assert.equal(afterRust.storedEngine, 'rust_cubecl');
  assert.match(afterRust.url, /\?lang=rust&engine=rust_cubecl$/);
  assert.equal(afterJulia.pyHidden, false);
  assert.equal(afterJulia.switchNoticeHidden, false);
  assert.equal(afterJulia.switchNoticeText, 'No Julia version for this example — showing Python JAX.');
});

test('should support roving-tabindex arrow, Home and End keys across tabs and header radio groups', () => {
  // Given: a header menu with language/engine radio groups and an inline switch with two tabs.
  let focusedNode = null;
  const makeNode = (dataset = {}) => {
    const listeners = new Map();
    const attrs = new Map();
    const classes = new Set();
    const node = {
      dataset,
      hidden: false,
      textContent: '',
      tabIndex: 0,
      children: [],
      className: '',
      classList: { add: (name) => classes.add(name), has: (name) => classes.has(name) },
      setAttribute: (name, value) => attrs.set(name, String(value)),
      getAttribute: (name) => attrs.get(name),
      addEventListener: (type, fn) => listeners.set(type, fn),
      dispatch: (type, event) => listeners.get(type)?.(event),
      focus: () => { focusedNode = node; },
      prepend(child) { this.children.unshift(child); },
      append(...nodes) { this.children.push(...nodes); },
      replaceChildren(...nodes) { this.children = [...nodes]; },
      querySelector: () => null,
      querySelectorAll: () => [],
    };
    return node;
  };

  const langPy = makeNode({ codeLangChoice: 'python' });
  const langRust = makeNode({ codeLangChoice: 'rust' });
  const langCpp = makeNode({ codeLangChoice: 'cpp' });
  const langGroup = makeNode();
  const engPyIree = makeNode({ codeEngineChoice: 'python_iree', engineLang: 'python' });
  const engPyJax = makeNode({ codeEngineChoice: 'python_jax', engineLang: 'python' });
  const engRustEdu = makeNode({ codeEngineChoice: 'rust_educational', engineLang: 'rust' });
  const engRustCube = makeNode({ codeEngineChoice: 'rust_cubecl', engineLang: 'rust' });
  const engineGroup = makeNode();
  const menuPanel = makeNode();
  menuPanel.hidden = true;
  const toggle = makeNode();
  const menu = makeNode();
  menu.querySelector = (selector) => ({
    '[data-code-switch-toggle]': toggle,
    '[data-code-switch-panel]': menuPanel,
    '[data-code-lang-group]': langGroup,
    '[data-code-engine-group]': engineGroup,
  })[selector] || null;
  menu.querySelectorAll = (selector) => {
    if (selector === '[data-code-lang-choice]') return [langPy, langRust, langCpp];
    if (selector === '[data-code-engine-choice]') return [engPyIree, engPyJax, engRustEdu, engRustCube];
    return [];
  };

  const pyPanel = makeNode({ lang: 'python', langLabel: 'Python', engine: 'python_jax', engineLabel: 'Python JAX', engines: 'python_jax' });
  const rustPanel = makeNode({ lang: 'rust', langLabel: 'Rust', engine: 'rust_cubecl', engineLabel: 'Rust CubeCL', engines: 'rust_cubecl' });
  const controlsHost = makeNode();
  const switchBlock = makeNode();
  switchBlock.querySelectorAll = (selector) => (selector === ':scope > [data-code-panel]' ? [pyPanel, rustPanel] : []);
  switchBlock.querySelector = (selector) => (selector === ':scope > [data-cs-controls]' ? controlsHost : null);

  const root = { dataset: {} };
  const stored = new Map();
  const fakeWindow = {
    location: { href: 'https://docs.example.invalid/page.html', search: '' },
    history: { state: null, replaceState: () => {} },
    addEventListener: () => {},
  };
  const fakeDocument = {
    createElement: () => makeNode(),
    addEventListener: () => {},
    dispatchEvent: () => {},
    querySelector: (selector) => (selector === '[data-code-switch-menu]' ? menu : null),
    querySelectorAll: (selector) => (selector === '[data-code-switch]' ? [switchBlock] : []),
  };
  const store = {
    get: (key) => (stored.has(key) ? stored.get(key) : null),
    set: (key, value) => stored.set(key, value),
  };

  const controller = initCodeSwitch({
    root,
    document: fakeDocument,
    window: fakeWindow,
    store,
    catalog: SAMPLE_CATALOG,
  });

  // When: opening the menu focuses the active language radio, and arrow/Home/End keys navigate groups.
  toggle.dispatch('click', {});
  assert.equal(menuPanel.hidden, false);
  assert.equal(focusedNode, langPy);

  langGroup.dispatch('keydown', { key: 'ArrowRight', target: langPy, preventDefault: () => {} });
  assert.deepEqual(controller.get(), { lang: 'rust', engine: 'rust_educational' });
  assert.equal(focusedNode, langRust);

  engineGroup.dispatch('keydown', { key: 'End', target: engRustEdu, preventDefault: () => {} });
  assert.deepEqual(controller.get(), { lang: 'rust', engine: 'rust_cubecl' });
  assert.equal(focusedNode, engRustCube);

  const tabList = controlsHost.children[0];
  const [pyTab, rustTab] = tabList.children;
  tabList.dispatch('keydown', { key: 'Home', target: rustTab, preventDefault: () => {} });
  assert.deepEqual(controller.get(), { lang: 'python', engine: 'python_jax' });
  assert.equal(focusedNode, pyTab);
});

test('should distinguish reference fallbacks, quiet first-visit notices and ARIA panel wiring', () => {
  // Given: a concept with a canonical reference variant plus one named engine variant.
  const variants = [
    { lang: 'python', langLabel: 'Python', engine: 'python_jax', engineLabel: 'Python JAX', engines: ['python_jax'], reference: false },
    { lang: 'python', langLabel: 'Python', engine: '', engineLabel: 'Canonical reference', engines: [], reference: true },
  ];
  // When: resolved for python_iree (not listed) vs python_jax (exact match).
  const ireeResolved = resolveCodeVariant(variants, { lang: 'python', engine: 'python_iree' }, SAMPLE_CATALOG);
  const jaxResolved = resolveCodeVariant(variants, { lang: 'python', engine: 'python_jax' }, SAMPLE_CATALOG);
  const refOnly = resolveCodeVariant([variants[1]], { lang: 'python', engine: 'python_iree' }, SAMPLE_CATALOG);
  // Then: reference variants never count as an exact engine match and always show a fallback notice.
  assert.equal(jaxResolved.fallbackNotice, null);
  assert.equal(ireeResolved.variant, variants[0]);
  assert.equal(ireeResolved.fallbackNotice, 'No Python IREE version for this example — showing Python JAX.');
  assert.equal(refOnly.variant, variants[1]);
  assert.equal(refOnly.fallbackNotice, 'No Python IREE version for this example — showing Canonical reference.');

  // Also verify quiet first-visit notice, tabpanel ARIA wiring, and dynamic toggle aria-label.
  const makeNode = (dataset = {}, id = '') => {
    const listeners = new Map();
    const attrs = new Map();
    const classes = new Set();
    return {
      id,
      dataset,
      hidden: false,
      textContent: '',
      tabIndex: 0,
      children: [],
      className: '',
      classList: {
        add: (name) => classes.add(name),
        toggle: (name, force) => (force ? classes.add(name) : classes.delete(name)),
        has: (name) => classes.has(name),
      },
      setAttribute: (name, value) => attrs.set(name, String(value)),
      getAttribute: (name) => attrs.get(name),
      addEventListener: (type, fn) => listeners.set(type, fn),
      dispatch: (type, event) => listeners.get(type)?.(event),
      prepend(child) { this.children.unshift(child); },
      append(...nodes) { this.children.push(...nodes); },
      replaceChildren(...nodes) { this.children = [...nodes]; },
      querySelector: () => null,
      querySelectorAll: () => [],
    };
  };
  const jaxPanel = makeNode({ lang: 'python', langLabel: 'Python', engine: 'python_jax', engineLabel: 'Python JAX', engines: 'python_jax' }, 'cs-demo-0');
  const refPanel = makeNode({ lang: 'python', langLabel: 'Python', engine: '', engineLabel: 'Canonical reference', engines: '', reference: 'true' }, 'cs-demo-1');
  const notice = makeNode();
  const controlsHost = makeNode();
  const switchBlock = makeNode();
  switchBlock.querySelectorAll = (s) => (s === ':scope > [data-code-panel]' ? [jaxPanel, refPanel] : []);
  switchBlock.querySelector = (s) => (s === ':scope > [data-code-fallback]' ? notice : s === ':scope > [data-cs-controls]' ? controlsHost : null);
  const toggle = makeNode();
  const menu = makeNode();
  menu.querySelector = (s) => (s === '[data-code-switch-toggle]' ? toggle : null);
  menu.querySelectorAll = () => [];
  const fakeWindow = { location: { href: 'https://docs.example.invalid/page.html', search: '' }, history: { state: null, replaceState: () => {} }, addEventListener: () => {} };
  const fakeDocument = {
    createElement: () => makeNode(),
    addEventListener: () => {},
    dispatchEvent: () => {},
    querySelector: (s) => (s === '[data-code-switch-menu]' ? menu : null),
    querySelectorAll: (s) => (s === '[data-code-switch]' ? [switchBlock] : []),
  };
  const controller = initCodeSwitch({
    root: { dataset: {} },
    document: fakeDocument,
    window: fakeWindow,
    store: { get: () => null, set: () => {} },
    catalog: SAMPLE_CATALOG,
  });
  // First visit (default python_iree not in block): fallback is quiet, ARIA wired, toggle labelled.
  assert.equal(notice.hidden, false);
  assert.equal(notice.classList.has('is-quiet'), true);
  assert.equal(toggle.getAttribute('aria-label'), 'Code language and engine: Python IREE');
  const [jaxTab, refTab] = controlsHost.children[0].children;
  assert.equal(jaxTab.getAttribute('aria-controls'), 'cs-demo-0');
  assert.equal(jaxPanel.getAttribute('role'), 'tabpanel');
  assert.equal(jaxPanel.getAttribute('aria-labelledby'), jaxTab.id);

  // Clicking the reference tab previews the reference panel locally without changing stored engine.
  refTab.dispatch('click', {});
  assert.equal(refPanel.hidden, false);
  assert.equal(jaxPanel.hidden, true);
  assert.equal(controller.get().engine, 'python_iree');

  // Explicit choice removes quiet styling and updates header toggle aria-label.
  controller.set({ lang: 'rust', engine: 'rust_cubecl' });
  assert.equal(notice.classList.has('is-quiet'), false);
  assert.equal(toggle.getAttribute('aria-label'), 'Code language and engine: Rust CubeCL');
});
