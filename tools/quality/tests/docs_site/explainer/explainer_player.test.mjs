import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../../../../..');
const explainerDir = path.join(repoRoot, 'tools/docs-site/assets/explainer');
const playerCssPath = path.join(explainerDir, 'player.css');
const guideCssPath = path.join(explainerDir, 'optim/guide.css');

function createPlayerDomHarness({ fullscreenEnabled = true, viewportWidth = 1280, viewportHeight = 800 } = {}) {
  class FakeClassList {
    constructor(owner) { this.owner = owner; this.set = new Set(); }
    sync() { this.owner.attrs.set('class', [...this.set].join(' ')); }
    load(val) { this.set = new Set(String(val || '').split(/\s+/).filter(Boolean)); }
    add(...items) { items.forEach((item) => this.set.add(item)); this.sync(); }
    remove(...items) { items.forEach((item) => this.set.delete(item)); this.sync(); }
    toggle(item, force) {
      const has = force === undefined ? !this.set.has(item) : Boolean(force);
      if (has) this.set.add(item); else this.set.delete(item);
      this.sync();
      return has;
    }
    contains(item) { return this.set.has(item); }
  }

  function parseSimpleChildren(markup, parent) {
    const out = [];
    const text = String(markup ?? '');
    const svgMatch = /<svg\b([^>]*)>([\s\S]*?)<\/svg>/i.exec(text);
    if (svgMatch) {
      const svg = new FakeElement('svg');
      const cls = /class="([^"]*)"/.exec(svgMatch[1]);
      if (cls) svg.className = cls[1];
      svg.parentNode = parent;
      const pathRe = /<(path|rect|circle)\b([^>]*)\/?>/gi;
      let m;
      while ((m = pathRe.exec(svgMatch[2]))) {
        const child = new FakeElement(m[1]);
        child.parentNode = svg;
        svg.children.push(child);
      }
      out.push(svg);
      return out;
    }
    const spanRe = /<span\b([^>]*)>([\s\S]*?)<\/span>/gi;
    let m;
    while ((m = spanRe.exec(text))) {
      const sp = new FakeElement('span');
      const cls = /class="([^"]*)"/.exec(m[1]);
      if (cls) sp.className = cls[1];
      const dk = /data-k="([^"]*)"/.exec(m[1]);
      if (dk) sp.dataset.k = dk[1];
      const tid = /data-term-id="([^"]*)"/.exec(m[1]);
      if (tid) sp.dataset.termId = tid[1];
      const role = /role="([^"]*)"/.exec(m[1]);
      if (role) sp.setAttribute('role', role[1]);
      sp._text = m[2].replace(/<[^>]+>/g, '');
      sp.parentNode = parent;
      out.push(sp);
    }
    return out;
  }

  class FakeElement {
    constructor(tagName) {
      this.tagName = String(tagName).toUpperCase();
      this.localName = String(tagName).toLowerCase();
      this.nodeType = 1;
      this.attrs = new Map();
      this.children = [];
      this.parentNode = null;
      this.listeners = new Map();
      this.hidden = false;
      this.tabIndex = 0;
      this.value = '';
      this.title = '';
      this._rect = { left: 0, top: 0, width: 960, height: 540, right: 960, bottom: 540 };
      this._offsetWidth = null;
      this._offsetHeight = 32;
      this.innerHTMLSets = 0;
      this.style = {
        opacity: '',
        display: '',
        left: '',
        top: '',
        transform: '',
        setProperty(name, val) { this[name] = String(val); },
        removeProperty(name) { delete this[name]; },
        getPropertyValue(name) { return this[name] || ''; },
      };
      this.classList = new FakeClassList(this);
      this.dataset = new Proxy({}, {
        get: (_, prop) => this.attrs.get(`data-${String(prop).replace(/[A-Z]/g, (ch) => `-${ch.toLowerCase()}`)}`),
        set: (_, prop, val) => {
          this.attrs.set(`data-${String(prop).replace(/[A-Z]/g, (ch) => `-${ch.toLowerCase()}`)}`, String(val));
          return true;
        },
        deleteProperty: (_, prop) => {
          this.attrs.delete(`data-${String(prop).replace(/[A-Z]/g, (ch) => `-${ch.toLowerCase()}`)}`);
          return true;
        },
      });
      this._text = '';
      this._html = '';
    }
    get firstChild() { return this.children[0] || (this._text ? { nodeType: 3, nodeValue: this._text } : null); }
    get firstElementChild() { return this.children[0] || null; }
    get childElementCount() { return this.children.length; }
    get className() { return this.attrs.get('class') || ''; }
    set className(val) { this.classList.load(val); this.attrs.set('class', String(val || '')); }
    get id() { return this.attrs.get('id') || ''; }
    set id(val) { this.attrs.set('id', String(val)); }
    get offsetWidth() {
      if (this._offsetWidth !== null) return this._offsetWidth;
      if (this.classList.contains('xp-tip')) return Math.min(this._text.length * 7 + 18, 280);
      if (this.classList.contains('xp-termpop')) return Math.min(340, viewportWidth - 24);
      return this._rect.width;
    }
    get offsetHeight() { return this._offsetHeight; }
    get offsetLeft() { return 0; }
    get textContent() { return this._text || this.children.map((ch) => ch.textContent).join(''); }
    set textContent(val) {
      for (const ch of this.children) ch.parentNode = null;
      this.children = [];
      this._text = String(val ?? '');
      this._html = '';
    }
    get innerHTML() { return this._html || this._text; }
    set innerHTML(val) {
      this.innerHTMLSets += 1;
      for (const ch of this.children) ch.parentNode = null;
      this._html = String(val ?? '');
      this._text = this._html.replace(/<[^>]+>/g, '');
      this.children = parseSimpleChildren(this._html, this);
    }
    setAttribute(name, val) {
      this.attrs.set(name, String(val));
      if (name === 'class') this.classList.load(val);
    }
    getAttribute(name) { return this.attrs.has(name) ? this.attrs.get(name) : null; }
    hasAttribute(name) { return this.attrs.has(name); }
    removeAttribute(name) { this.attrs.delete(name); }
    append(...nodes) {
      for (const node of nodes) {
        if (typeof node === 'string') { this._text += node; continue; }
        if (!node) continue;
        if (node.parentNode && node.parentNode !== this) {
          const prev = node.parentNode.children.indexOf(node);
          if (prev >= 0) node.parentNode.children.splice(prev, 1);
        }
        node.parentNode = this;
        this.children.push(node);
      }
    }
    appendChild(node) { this.append(node); return node; }
    prepend(node) { if (node) { node.parentNode = this; this.children.unshift(node); } }
    insertBefore(node, ref) {
      node.parentNode = this;
      const idx = this.children.indexOf(ref);
      if (idx < 0) this.children.push(node); else this.children.splice(idx, 0, node);
      return node;
    }
    remove() {
      if (!this.parentNode) return;
      const idx = this.parentNode.children.indexOf(this);
      if (idx >= 0) this.parentNode.children.splice(idx, 1);
      this.parentNode = null;
    }
    replaceChildren(...nodes) {
      for (const ch of this.children) ch.parentNode = null;
      this.children = [];
      this._text = '';
      this._html = '';
      this.append(...nodes);
    }
    contains(other) {
      if (other === this) return true;
      return this.children.some((child) => child.contains?.(other));
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    removeEventListener(type, fn) {
      const list = this.listeners.get(type);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    }
    dispatchEvent(rawEvent) {
      // Standard W3C DOM dispatch: build propagation path before invoking listeners.
      const pathNodes = [];
      let cur = this;
      while (cur) {
        pathNodes.push(cur);
        cur = cur.parentNode;
      }
      const event = {
        ...rawEvent,
        target: this,
        defaultPrevented: false,
        _stopped: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() { this._stopped = true; },
      };
      for (const node of pathNodes) {
        if (event._stopped) break;
        event.currentTarget = node;
        for (const fn of [...(node.listeners.get(event.type) || [])]) {
          fn(event);
        }
      }
      return !event.defaultPrevented;
    }
    click() { this.dispatchEvent({ type: 'click', detail: 1 }); }
    focus() { document.activeElement = this; }
    scrollIntoView() {}
    setPointerCapture() {}
    releasePointerCapture() {}
    getBoundingClientRect() {
      if (this.classList.contains('xp-tip')) {
        const w = this.offsetWidth;
        const h = this.offsetHeight;
        const pr = this.parentNode?._rect || { left: 0, top: 0 };
        const left = pr.left + (parseFloat(this.style.left) || 0);
        const top = pr.top + (parseFloat(this.style.top) || 0);
        return { left, top, width: w, height: h, right: left + w, bottom: top + h };
      }
      return { ...this._rect };
    }
    getBBox() { return { x: 0, y: 0, width: 100, height: 24 }; }
    getTotalLength() { return 100; }
    getPointAtLength() { return { x: 0, y: 0 }; }
    getContext() { return { font: '', measureText: (text) => ({ width: String(text || '').length * 8 }) }; }
    requestFullscreen() {
      if (!fullscreenEnabled) return Promise.reject(new Error('fullscreen disabled'));
      document.fullscreenElement = this;
      document.dispatchEvent({ type: 'fullscreenchange' });
      return Promise.resolve();
    }
    matches(selector) {
      for (const part of selector.split(',').map((s) => s.trim())) {
        const cleaned = part.replace(/^:scope\s*>\s*/, '').trim();
        if (!cleaned) continue;
        if (cleaned.includes('.') || cleaned.includes('[')) {
          const tagMatch = /^([a-z0-9-]+)?/i.exec(cleaned);
          const tag = tagMatch?.[1];
          if (tag && this.localName !== tag.toLowerCase()) continue;
          const classes = [...cleaned.matchAll(/\.([a-zA-Z0-9_-]+)/g)].map((m) => m[1]);
          if (classes.some((c) => !this.classList.contains(c))) continue;
          const attrs = [...cleaned.matchAll(/\[([^=\]]+)(?:="([^"]*)")?\]/g)];
          const attrOk = attrs.every(([, k, v]) => (v === undefined ? this.attrs.has(k) : this.attrs.get(k) === v));
          if (attrOk) return true;
        } else if (this.localName === cleaned.toLowerCase()) {
          return true;
        }
      }
      return false;
    }
    querySelectorAll(selector) {
      const out = [];
      const walk = (node) => {
        for (const child of node.children) {
          if (child.matches(selector)) out.push(child);
          walk(child);
        }
      };
      walk(this);
      return out;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    closest(selector) {
      let cur = this;
      while (cur) {
        if (cur.matches(selector)) return cur;
        cur = cur.parentNode;
      }
      return null;
    }
  }

  const byId = new Map();
  const rootEl = new FakeElement('html');
  const bodyEl = new FakeElement('body');
  bodyEl.parentNode = rootEl;
  rootEl.children.push(bodyEl);
  const docListeners = new Map();
  const document = {
    documentElement: rootEl,
    body: bodyEl,
    hidden: false,
    activeElement: null,
    fullscreenEnabled,
    fullscreenElement: null,
    fonts: { ready: Promise.resolve(), addEventListener() {} },
    createElement(tag) { return new FakeElement(tag); },
    createElementNS(_, tag) { return new FakeElement(tag); },
    getElementById(id) { return byId.get(id) || null; },
    querySelectorAll(sel) { return bodyEl.querySelectorAll(sel); },
    querySelector(sel) { return bodyEl.querySelector(sel); },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const list = docListeners.get(type);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    },
    dispatchEvent(event) {
      for (const fn of [...(docListeners.get(event.type) || [])]) fn(event);
    },
    exitFullscreen() {
      this.fullscreenElement = null;
      this.dispatchEvent({ type: 'fullscreenchange' });
      return Promise.resolve();
    },
  };

  const winListeners = new Map();
  const globals = {
    document,
    window: null,
    Node: FakeElement,
    Element: FakeElement,
    HTMLElement: FakeElement,
    SVGElement: FakeElement,
    NodeList: class FakeNodeList {},
    HTMLCollection: class FakeHTMLCollection {},
    innerWidth: viewportWidth,
    innerHeight: viewportHeight,
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    getComputedStyle: () => ({
      position: 'absolute',
      fontStyle: 'normal',
      fontWeight: '560',
      fontSize: '16px',
      fontFamily: 'Inter',
      paddingLeft: '14px',
      paddingRight: '14px',
      borderLeftWidth: '1px',
      getPropertyValue: () => '',
    }),
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const list = winListeners.get(type);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    },
    dispatchWindowEvent(type) {
      for (const fn of [...(winListeners.get(type) || [])]) fn({ type });
    },
    location: { href: 'http://127.0.0.1/watch-inference.html', hash: '', pathname: '/watch-inference.html', search: '' },
    history: { state: null, replaceState() {} },
    localStorage: { getItem: () => null, setItem() {} },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    performance: { now: () => 0 },
    KAMERTON: { data: {} },
  };
  globals.window = globals;

  const keys = Object.keys(globals);
  const saved = Object.fromEntries(keys.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  for (const k of keys) {
    Object.defineProperty(globalThis, k, { value: globals[k], writable: true, configurable: true });
  }
  const restore = () => {
    for (const k of keys) {
      if (saved[k] === undefined) delete globalThis[k];
      else Object.defineProperty(globalThis, k, saved[k]);
    }
  };

  return { FakeElement, document, bodyEl, byId, globals, restore };
}

function sampleVideo() {
  const longText = [
    'First sentence explains how every neuron multiplies each input by a learned weight and adds the products together into one running number.',
    'Second sentence continues explaining why keeping the caption box at one steady two-line height stops the page from jumping during playback.',
    'Third sentence adds extra detail so long narration splits cleanly into multiple timed two-line pages while the full text stays in the transcript.',
  ].join(' ');
  return {
    id: 'test-video',
    title: 'Sample Explainer Video',
    chapters: [{ id: 'ch1', title: 'Chapter One' }],
    steps: [
      {
        id: 'step-short',
        chapter: 'ch1',
        title: 'Short step',
        caption: { simple: 'Short caption.', expert: 'Short caption.' },
        state() {},
        play() { return { duration: 1000, seek() {}, cancel() {} }; },
      },
      {
        id: 'step-long',
        chapter: 'ch1',
        title: 'A deliberately long step title that exceeds one hundred and twenty pixels on narrow screens',
        caption: { simple: longText, expert: longText },
        state() {},
        play() { return { duration: 2000, seek() {}, cancel() {} }; },
      },
    ],
  };
}

test('clicking the center SVG triangle inside .xp-big starts playback and keeps playing', async () => {
  const harness = createPlayerDomHarness();
  try {
    const { mountPlayer } = await import('../../../../docs-site/assets/explainer/player.js');
    const stage = new harness.FakeElement('div');
    harness.bodyEl.append(stage);
    const api = mountPlayer(stage, sampleVideo(), { level: 'simple', theme: 'dark' });
    await new Promise((resolve) => setTimeout(resolve, 20));

    assert.equal(api.debug.state().playing, false);
    assert.equal(api.el.classList.contains('has-cover'), true);

    const big = api.el.querySelector('.xp-big');
    const svg = big.querySelector('svg');
    const pathEl = svg.querySelector('path');
    assert.ok(svg && pathEl, 'expected <svg><path/></svg> inside .xp-big');
    const setsBeforePlay = big.innerHTMLSets;

    // Simulate a real mouse click hitting the geometric center <path> inside the <svg> play icon.
    pathEl.dispatchEvent({ type: 'click', detail: 1 });

    assert.equal(api.debug.state().playing, true, 'playback must stay active after clicking the center triangle');
    assert.equal(api.el.classList.contains('has-cover'), false, 'start cover must be removed after center click');
    assert.equal(big.innerHTMLSets, setsBeforePlay, 'big.innerHTML must not be rewritten when icon state is unchanged');
    assert.equal(pathEl.parentNode, svg, 'clicked SVG child must stay attached when icon state is unchanged');

    // Also verify the end-card Replay icon click starts playback from the start without immediately pausing.
    api.debug.seek(api.debug.state().total);
    assert.equal(api.el.classList.contains('has-cover'), true);
    const replayPath = big.querySelector('svg path') || big.querySelector('svg')?.querySelector('path');
    assert.ok(replayPath, 'expected replay SVG path on end card');
    replayPath.dispatchEvent({ type: 'click', detail: 1 });
    assert.equal(api.debug.state().playing, true, 'replay center click must start and keep playing');
    assert.equal(api.el.classList.contains('has-cover'), false, 'end cover must be removed on replay click');
    api.pause();
  } finally {
    harness.restore();
  }
});

test('scrubber tooltip clamps horizontally and flips vertically when scrolled near viewport top', async () => {
  const harness = createPlayerDomHarness({ viewportWidth: 360, viewportHeight: 800 });
  try {
    const { mountPlayer } = await import('../../../../docs-site/assets/explainer/player.js');
    const stage = new harness.FakeElement('div');
    harness.bodyEl.append(stage);
    const api = mountPlayer(stage, sampleVideo(), { level: 'simple', theme: 'dark' });
    await new Promise((resolve) => setTimeout(resolve, 20));

    const scrub = api.el.querySelector('.xp-scrub');
    const trackEl = api.el.querySelector('.xp-track');
    const tip = api.el.querySelector('.xp-tip');
    tip._offsetWidth = 260;
    tip._offsetHeight = 42;

    const parsePx = (value, label) => {
      const m = /^(-?\d+(?:\.\d+)?)px$/.exec(value || '');
      assert.ok(m, `expected pixel value for ${label}, got: ${value}`);
      return parseFloat(m[1]);
    };
    const readTipPos = () => {
      assert.ok(!tip.style.transform, `tooltip must position via left/top instead of transform, got: ${tip.style.transform}`);
      return { x: parsePx(tip.style.left, 'left'), y: parsePx(tip.style.top, 'top') };
    };

    // Centered scroll: tooltip sits above the track and stays within [0, 360] x [0, 800].
    scrub._rect = { left: 10, top: 400, width: 340, height: 20, right: 350, bottom: 420 };
    trackEl._rect = { left: 10, top: 409, width: 340, height: 8, right: 350, bottom: 417 };
    for (const clientX of [10, 180, 350]) {
      scrub.dispatchEvent({ type: 'pointermove', clientX, pointerId: 1 });
      assert.equal(tip.hidden, false);
      const { x, y } = readTipPos();
      const left = scrub._rect.left + x;
      const right = left + tip.offsetWidth;
      const top = scrub._rect.top + y;
      const bottom = top + tip.offsetHeight;
      assert.equal(tip.dataset.side, 'above');
      assert.ok(left >= 0 && right <= 360, `tooltip clipped horizontally at clientX=${clientX}: [${left}, ${right}]`);
      assert.ok(left >= scrub._rect.left - 0.5 && right <= scrub._rect.right + 0.5, `tooltip overflowed scrubber`);
      assert.ok(top >= 0 && bottom <= 800, `tooltip clipped vertically at clientX=${clientX}: [${top}, ${bottom}]`);
    }

    // Scrolled near viewport top (y=15, 2-line 42px tip): must flip below track so top >= 0.
    scrub._rect = { left: 10, top: 15, width: 340, height: 20, right: 350, bottom: 35 };
    trackEl._rect = { left: 10, top: 24, width: 340, height: 8, right: 350, bottom: 32 };
    scrub.dispatchEvent({ type: 'pointermove', clientX: 180, pointerId: 1 });
    assert.equal(tip.hidden, false);
    const nearTop = readTipPos();
    const nearTopY = scrub._rect.top + nearTop.y;
    const nearBottomY = nearTopY + tip.offsetHeight;
    assert.equal(tip.dataset.side, 'below', 'tooltip must flip below track when scrolled near top');
    assert.ok(nearTopY >= scrub._rect.bottom && nearBottomY <= 800, `near-top tooltip out of bounds: [${nearTopY}, ${nearBottomY}]`);

    // Sticky site header occupying y=0..60 with scrubber at y=70: must flip below track.
    const header = new harness.FakeElement('header');
    header.className = 'site-header';
    header._rect = { left: 0, top: 0, width: 360, height: 60, right: 360, bottom: 60 };
    harness.bodyEl.prepend(header);
    scrub._rect = { left: 10, top: 70, width: 340, height: 20, right: 350, bottom: 90 };
    trackEl._rect = { left: 10, top: 79, width: 340, height: 8, right: 350, bottom: 87 };
    scrub.dispatchEvent({ type: 'pointermove', clientX: 180, pointerId: 1 });
    const underHeader = readTipPos();
    assert.equal(tip.dataset.side, 'below', 'tooltip must flip below track when sticky header leaves too little room above');
    assert.ok(scrub._rect.top + underHeader.y >= 60, 'tooltip must not sit behind sticky header');

    // Narrow 360px layout-overflow regression: moving from a right-edge short title (183px at x=123)
    // to a left-edge long title (266px) must reset left/top to 0px BEFORE measuring width,
    // and commit final left/top without transform so layout recomputes scrollWidth.
    scrub._rect = { left: 27, top: 400, width: 306, height: 20, right: 333, bottom: 420 };
    trackEl._rect = { left: 27, top: 409, width: 306, height: 8, right: 333, bottom: 417 };
    const measuredAt = [];
    let liveWidth = 183;
    Object.defineProperty(tip, 'offsetWidth', {
      configurable: true,
      get() {
        measuredAt.push({ left: tip.style.left, top: tip.style.top, transform: tip.style.transform || '' });
        return liveWidth;
      },
    });
    scrub.dispatchEvent({ type: 'pointermove', clientX: 331, pointerId: 1 });
    assert.equal(parsePx(tip.style.left, 'right-end left'), 123);

    liveWidth = 266;
    api.steps[0].title = 'A deliberately long step title that wraps onto two lines and stays inside viewport bounds';
    scrub.dispatchEvent({ type: 'pointermove', clientX: 28, pointerId: 1 });
    const lastMeasure = measuredAt[measuredAt.length - 1];
    assert.equal(lastMeasure.left, '0px', 'tooltip left must reset to 0px before layout-forcing width measurement');
    assert.equal(lastMeasure.top, '0px', 'tooltip top must reset to 0px before layout-forcing width measurement');
    assert.equal(lastMeasure.transform, '', 'tooltip must not use transform positioning');
    const longLeft = readTipPos();
    assert.equal(longLeft.x, 0);
    assert.ok(scrub._rect.left + longLeft.x >= 0 && scrub._rect.left + longLeft.x + liveWidth <= 360);

    // Defensive fallback when scrubber is narrower than tip width: viewport bounds still win.
    scrub._rect = { left: 100, top: 400, width: 200, height: 20, right: 300, bottom: 420 };
    trackEl._rect = { left: 100, top: 409, width: 200, height: 8, right: 300, bottom: 417 };
    liveWidth = 260;
    scrub.dispatchEvent({ type: 'pointermove', clientX: 295, pointerId: 1 });
    const tightRight = readTipPos();
    assert.ok(
      scrub._rect.left + tightRight.x >= 0 && scrub._rect.left + tightRight.x + liveWidth <= 360,
      `narrow-scrubber tooltip overflowed viewport: [${scrub._rect.left + tightRight.x}, ${scrub._rect.left + tightRight.x + liveWidth}]`,
    );

    // Window scroll closes open tooltip.
    harness.globals.dispatchWindowEvent('scroll');
    assert.equal(tip.hidden, true, 'scroll must hide open timeline tooltip');
  } finally {
    harness.restore();
  }
});

test('subtitle container never uses HTML hidden attribute so docked height stays reserved from start card through playback', async () => {
  const harness = createPlayerDomHarness();
  try {
    const { mountPlayer } = await import('../../../../docs-site/assets/explainer/player.js');
    const stage = new harness.FakeElement('div');
    harness.bodyEl.append(stage);
    const api = mountPlayer(stage, sampleVideo(), { level: 'simple', theme: 'dark' });
    await new Promise((resolve) => setTimeout(resolve, 20));

    const sub = api.el.querySelector('.xp-sub');
    assert.equal(sub.hidden, false, '.xp-sub must never set hidden=true on start card');
    assert.equal(sub.hasAttribute('hidden'), false, '.xp-sub must never carry HTML hidden attribute');
    assert.equal(sub.dataset.sub, 'off');
    assert.equal(sub.getAttribute('aria-hidden'), 'true');

    // Start playing: sub becomes visually active without changing hidden attribute.
    api.play();
    api.debug.seek(api.debug.layout[0].t0 + 20);
    assert.equal(sub.hidden, false);
    assert.equal(sub.hasAttribute('hidden'), false);
    assert.equal(sub.dataset.sub, 'on');
    assert.equal(sub.hasAttribute('aria-hidden'), false);

    // Toggle CC off: sub hides via data-sub="off", still never setting hidden attribute.
    api.el.querySelector('.xp-btn-cc').click();
    assert.equal(sub.hidden, false);
    assert.equal(sub.hasAttribute('hidden'), false);
    assert.equal(sub.dataset.sub, 'off');
    assert.equal(sub.getAttribute('aria-hidden'), 'true');
  } finally {
    harness.restore();
  }
});

test('long step captions paginate into max-2-line timed chunks when CC is off while transcript keeps full text', async () => {
  const harness = createPlayerDomHarness({ viewportWidth: 960, viewportHeight: 800 });
  try {
    const { mountPlayer } = await import('../../../../docs-site/assets/explainer/player.js');
    const stage = new harness.FakeElement('div');
    const transcript = new harness.FakeElement('div');
    harness.bodyEl.append(stage, transcript);
    const api = mountPlayer(stage, sampleVideo(), { level: 'simple', theme: 'dark' }, { transcript });
    await new Promise((resolve) => setTimeout(resolve, 20));

    // Turn CC off and inspect long step at start vs near end.
    api.el.querySelector('.xp-btn-cc').click();
    assert.equal(api.el.dataset.cc, 'off');

    const longLayout = api.debug.layout[1];
    api.debug.seek(longLayout.t0 + 10);
    const capText = api.el.querySelector('.xp-cap-text');
    const firstPage = capText.textContent.trim();
    const fullText = api.debug.cues[1].cue.text;

    assert.ok(firstPage.length > 0, 'expected first paginated caption chunk when CC is off');
    assert.ok(firstPage.length < fullText.length, 'long step must paginate in .xp-cap-text instead of dumping all sentences');
    assert.ok(transcript.textContent.includes('Third sentence adds extra detail'), 'transcript must keep complete step text');

    // Advance near end of the long step narration and confirm pagination advances to a later page.
    api.debug.seek(longLayout.t0 + Math.max(0, longLayout.narr - 200));
    const lastPage = capText.textContent.trim();
    assert.notEqual(lastPage, firstPage, 'timed caption page must advance with playhead');
  } finally {
    harness.restore();
  }
});

test('fullscreen button gates on fullscreenEnabled, targets root .xp, and re-parents glossary popover', async () => {
  const supported = createPlayerDomHarness({ fullscreenEnabled: true });
  try {
    const { mountPlayer } = await import('../../../../docs-site/assets/explainer/player.js');
    const stage = new supported.FakeElement('div');
    supported.bodyEl.append(stage);
    const api = mountPlayer(stage, sampleVideo(), { level: 'simple', theme: 'dark' });
    await new Promise((resolve) => setTimeout(resolve, 20));

    const bFull = api.el.querySelector('.xp-btn-full');
    assert.ok(bFull, 'fullscreen button must exist in controls bar');
    assert.equal(bFull.hidden, false, 'fullscreen button must be visible when fullscreenEnabled is true');

    const termPop = supported.document.body.querySelector('.xp-termpop');
    assert.ok(termPop, 'glossary popover starts on document.body');

    bFull.click();
    assert.equal(supported.document.fullscreenElement, api.el, 'requestFullscreen must target root .xp');
    assert.equal(bFull.getAttribute('aria-pressed'), 'true');
    assert.equal(api.el.querySelector('.xp-svg').getAttribute('preserveAspectRatio'), 'xMidYMid meet');
    assert.equal(termPop.parentNode, api.el, 'glossary popover must re-parent inside root .xp during fullscreen');

    // Pressing F exits fullscreen, restores preserveAspectRatio, and moves popover back to document.body.
    api.el.dispatchEvent({ type: 'keydown', key: 'f' });
    assert.equal(supported.document.fullscreenElement, null);
    assert.equal(bFull.getAttribute('aria-pressed'), 'false');
    assert.equal(api.el.querySelector('.xp-svg').getAttribute('preserveAspectRatio'), 'xMidYMid slice');
    assert.equal(termPop.parentNode, supported.document.body);
  } finally {
    supported.restore();
  }

  const unsupported = createPlayerDomHarness({ fullscreenEnabled: false });
  try {
    const { mountPlayer } = await import('../../../../docs-site/assets/explainer/player.js');
    const stage = new unsupported.FakeElement('div');
    unsupported.bodyEl.append(stage);
    const api = mountPlayer(stage, sampleVideo(), { level: 'simple', theme: 'dark' });
    await new Promise((resolve) => setTimeout(resolve, 20));

    const bFull = api.el.querySelector('.xp-btn-full');
    assert.ok(bFull, 'fullscreen button element exists');
    assert.equal(bFull.hidden, true, 'fullscreen button must be hidden when fullscreenEnabled is false');
  } finally {
    unsupported.restore();
  }
});

test('glossary term popover clamps strictly inside viewport bounds at bottom-right edge', async () => {
  const harness = createPlayerDomHarness({ viewportWidth: 420, viewportHeight: 500 });
  try {
    const { mountPlayer } = await import('../../../../docs-site/assets/explainer/player.js');
    const stage = new harness.FakeElement('div');
    harness.bodyEl.append(stage);
    const glossary = {
      terms: {
        weight: { name: 'Weight', symbol: 'W', meaning: 'A learned multiplier applied to an input.', token: 'w' },
      },
    };
    const narration = {
      tracks: {
        guided: {
          'test-video': [
            { step: 'step-short', text: 'Each weight scales an input.', terms: [{ phrase: 'weight', token: 'w', term: 'weight' }] },
          ],
        },
      },
    };
    const api = mountPlayer(stage, sampleVideo(), { level: 'simple', theme: 'dark' }, { narration: { narration, glossary } });
    await new Promise((resolve) => setTimeout(resolve, 25));

    api.seekStep(0);
    const subBox = api.el.querySelector('.xp-sub-box');
    const termBtn = subBox.querySelector('.xp-term');
    assert.ok(termBtn, 'expected glossary term button in subtitle');
    termBtn._rect = { left: 390, top: 470, right: 415, bottom: 492, width: 25, height: 22 };
    const termPop = harness.document.body.querySelector('.xp-termpop');
    termPop._offsetWidth = 300;
    termPop._offsetHeight = 90;

    termBtn.dispatchEvent({ type: 'click', detail: 0 });
    assert.equal(termPop.hidden, false);
    const left = parseFloat(termPop.style.left);
    const top = parseFloat(termPop.style.top);
    assert.ok(left >= 12 && left + termPop.offsetWidth <= 420 - 12, `popover horizontal bounds out of viewport: left=${left}`);
    assert.ok(top >= 8 && top + termPop.offsetHeight <= 500 - 8, `popover vertical bounds out of viewport: top=${top}`);
  } finally {
    harness.restore();
  }
});

test('every narration step in inference and training chunks into max-2-line pages across wide and narrow widths', async () => {
  const { buildCue, chunkCue, resolveText } = await import('../../../../docs-site/assets/explainer/narration.js');
  const dataDir = path.join(repoRoot, 'tools/docs-site/data/explainer');
  const trace = JSON.parse(fs.readFileSync(path.join(dataDir, 'trace.json'), 'utf8'));
  const narration = JSON.parse(fs.readFileSync(path.join(dataDir, 'narration.json'), 'utf8'));
  const measure = (s) => String(s).length * 8.5;
  const lineCount = (tokens, k0, k1, W) => {
    const sp = measure(' ');
    let lines = 1;
    let x = 0;
    for (let k = k0; k <= k1; k += 1) {
      const w = tokens[k].num ? measure(tokens[k].text.replace(/\d/g, '0')) : measure(tokens[k].text);
      if (x === 0) x = w;
      else if (x + sp + w <= W) x += sp + w;
      else { lines += 1; x = w; }
    }
    return lines;
  };

  let checked = 0;
  for (const [trackName, videos] of Object.entries(narration.tracks)) {
    for (const [videoName, entries] of Object.entries(videos)) {
      for (const entry of entries) {
        const text = resolveText(entry.text, trace);
        const cue = buildCue({ text, terms: entry.terms || [], key: entry.step });
        for (const width of [280, 620]) {
          const chunks = chunkCue(cue, width, measure, 2);
          assert.ok(chunks.length >= 1, `${trackName}/${videoName}/${entry.step}: empty chunks`);
          for (let idx = 0; idx < chunks.length; idx += 1) {
            const ch = chunks[idx];
            const lines = lineCount(cue.tokens, ch.k0, ch.k1, width);
            assert.ok(lines <= 2, `${trackName}/${videoName}/${entry.step} width=${width}: chunk ${idx} has ${lines} lines`);
            if (idx > 0) {
              assert.ok(ch.show >= chunks[idx - 1].show, `${trackName}/${videoName}/${entry.step}: non-monotonic chunk timing`);
            }
          }
        }
        checked += 1;
      }
    }
  }
  assert.equal(checked, 154);
});

test('CSS rules enforce cover stacking, non-interactive icons, fixed heights, and no hover track shift', () => {
  const playerCss = fs.readFileSync(playerCssPath, 'utf8');
  const guideCss = fs.readFileSync(guideCssPath, 'utf8');

  // Cover sits above HUD/recap (z-index >= 4) and guide disables pointer-events under cover.
  const coverRule = /\.xp-cover\s*\{[^}]*z-index:\s*(\d+)/.exec(playerCss);
  assert.ok(coverRule && Number(coverRule[1]) >= 4, 'expected .xp-cover z-index >= 4');
  assert.match(guideCss, /\.xp\.has-cover\s+:is\(\.xg-hud,\s*\.xg-recap,\s*\.xg-bridge\)[^}]*pointer-events:\s*none/);

  // Icons do not intercept pointer targets inside buttons.
  assert.match(playerCss, /\.xp-big-ico\s*\{[^}]*pointer-events:\s*none/);
  assert.match(playerCss, /\.xp-ico\s*\{[^}]*pointer-events:\s*none/);

  // Scrubber track height never changes on hover (no layout shift), and tooltip stays bounded to scrubber width.
  assert.doesNotMatch(playerCss, /\.xp-scrub:hover\s+\.xp-track\s*\{[^}]*height:/);
  assert.match(playerCss, /\.xp-tip\s*\{[^}]*max-width:\s*min\(100%,\s*34ch\)/);

  // CC toggle and start-card state use data-sub instead of [hidden] so reset [hidden] !important cannot collapse docked subtitles.
  assert.doesNotMatch(playerCss, /\.xp-sub\[hidden\]/);
  assert.match(playerCss, /\.xp-sub\[data-sub="off"\]/);
  assert.doesNotMatch(playerCss, /\.xp\[data-cc="off"\]\s+\.xp-sub\s*\{\s*display:\s*none\s*!important/);
  assert.doesNotMatch(playerCss, /\.xp\[data-cc="on"\]\s+\.xp-caption\s*\{\s*min-height:\s*0/);

  // Fullscreen layout rules exist for standard and webkit prefixes.
  assert.match(playerCss, /\.xp:fullscreen/);
  assert.match(playerCss, /\.xp:-webkit-full-screen/);
});

test('browser checks share one CDP and static server helper module without duplicating plumbing', async () => {
  const buildToolsDir = path.join(repoRoot, 'tools/docs-site/build-tools');
  const helper = await import('../../../../docs-site/build-tools/browser-cdp.mjs');
  assert.equal(typeof helper.launchBrowser, 'function');
  assert.equal(typeof helper.startStaticServer, 'function');
  assert.equal(typeof helper.sleep, 'function');
  assert.equal(helper.MIME_TYPES['.mp3'], 'audio/mpeg');

  const requested = [];
  const srv = await helper.startStaticServer(buildToolsDir, {
    onRequest: (method, url) => requested.push([method, url]),
  });
  try {
    const ok = await fetch(srv.base + 'browser-cdp.mjs');
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get('content-type'), 'text/javascript');
    const missing = await fetch(srv.base + 'does-not-exist.html');
    assert.equal(missing.status, 404);
    assert.ok(requested.some(([, u]) => u === '/browser-cdp.mjs'));
  } finally {
    srv.close();
  }

  for (const name of ['smoke.mjs', 'scroll-check.mjs', 'player-check.mjs']) {
    const src = fs.readFileSync(path.join(buildToolsDir, name), 'utf8');
    assert.match(src, /from '\.\/browser-cdp\.mjs'/, `${name}: must import shared browser-cdp.mjs`);
    assert.doesNotMatch(src, /DevTools listening on/, `${name}: must not duplicate Chromium CDP bootstrap`);
    assert.doesNotMatch(src, /http\.createServer/, `${name}: must not duplicate static file server`);
  }
});

test('both inference and training films pass center-click play, tooltip clamp, caption paging, and fullscreen in Guided and Expert', async () => {
  const animeCandidates = [
    path.join(repoRoot, 'build/quality/docs-site-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
    path.join(repoRoot, 'tools/docs-site/build-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
  ];
  const animePath = animeCandidates.find((p) => fs.existsSync(p));
  assert.ok(animePath, 'animejs UMD bundle not found');
  const dataDir = path.join(repoRoot, 'tools/docs-site/data/explainer');
  const dataMap = {
    'explainer-trace': JSON.parse(fs.readFileSync(path.join(dataDir, 'trace.json'), 'utf8')),
    'explainer-storyboard': JSON.parse(fs.readFileSync(path.join(dataDir, 'storyboard.json'), 'utf8')),
    'explainer-narration': JSON.parse(fs.readFileSync(path.join(dataDir, 'narration.json'), 'utf8')),
    'explainer-glossary': JSON.parse(fs.readFileSync(path.join(dataDir, 'glossary.json'), 'utf8')),
    'explainer-audio-manifest': null,
  };

  for (const [figureName, transcriptId] of [
    ['explainer-inference', 'xp-transcript-inference'],
    ['explainer-training', 'xp-transcript-training'],
  ]) {
    const harness = createPlayerDomHarness({ fullscreenEnabled: true, viewportWidth: 420, viewportHeight: 800 });
    const savedAnime = Object.getOwnPropertyDescriptor(globalThis, 'anime');
    try {
      const animeSandbox = { ...harness.globals };
      animeSandbox.window = animeSandbox;
      animeSandbox.self = animeSandbox;
      animeSandbox.globalThis = animeSandbox;
      vm.runInNewContext(fs.readFileSync(animePath, 'utf8'), animeSandbox, { filename: 'anime.umd.min.js' });
      Object.defineProperty(globalThis, 'anime', { value: animeSandbox.anime, writable: true, configurable: true });

      const mod = await import(`../../../../docs-site/assets/figures/${figureName}.js`);
      const stage = new harness.FakeElement('div');
      const transcript = new harness.FakeElement('div');
      transcript.id = transcriptId;
      harness.byId.set(transcriptId, transcript);
      harness.bodyEl.append(stage, transcript);

      const siteCtx = {
        level: 'simple',
        theme: 'dark',
        reducedMotion: false,
        onLevelChange: () => () => {},
        onThemeChange: () => () => {},
        data: (key) => Promise.resolve(dataMap[key]),
      };
      const api = await mod.default(stage, siteCtx);
      await new Promise((resolve) => setTimeout(resolve, 40));

      for (const trackName of ['guided', 'expert']) {
        if (api.track !== trackName) api.setTrack(trackName);
        api.stop();
        const big = api.el.querySelector('.xp-big');
        const pathEl = big.querySelector('svg').querySelector('path');
        pathEl.dispatchEvent({ type: 'click', detail: 1 });
        assert.equal(api.debug.state().playing, true, `${figureName}/${trackName}: center click must start playback`);
        assert.equal(api.el.classList.contains('has-cover'), false, `${figureName}/${trackName}: cover must hide`);
        api.pause();

        // Tooltip clamping at left and right edges on a narrow 420px viewport.
        const scrub = api.el.querySelector('.xp-scrub');
        const trackEl = api.el.querySelector('.xp-track');
        const tip = api.el.querySelector('.xp-tip');
        scrub._rect = { left: 10, top: 400, width: 400, height: 20, right: 410, bottom: 420 };
        trackEl._rect = { left: 10, top: 409, width: 400, height: 8, right: 410, bottom: 417 };
        tip._offsetWidth = 260;
        for (const clientX of [10, 410]) {
          scrub.dispatchEvent({ type: 'pointermove', clientX, pointerId: 1 });
          assert.ok(!tip.style.transform, `${figureName}/${trackName}: tooltip must use left/top instead of transform`);
          const left = scrub._rect.left + parseFloat(tip.style.left);
          const top = scrub._rect.top + parseFloat(tip.style.top);
          assert.ok(left >= 0 && left + tip.offsetWidth <= 420, `${figureName}/${trackName}: tooltip horizontal overflow at ${clientX}`);
          assert.ok(top >= 0 && top + tip.offsetHeight <= 800, `${figureName}/${trackName}: tooltip vertical overflow at ${clientX}`);
        }

        // Longest step paginates when CC is off while transcript keeps full text.
        if (api.el.dataset.cc !== 'off') api.el.querySelector('.xp-btn-cc').click();
        let longIdx = 0;
        api.debug.cues.forEach((c, i) => {
          if ((c?.cue.text.length || 0) > (api.debug.cues[longIdx]?.cue.text.length || 0)) longIdx = i;
        });
        const L = api.debug.layout[longIdx];
        const capText = api.el.querySelector('.xp-cap-text');
        api.debug.seek(L.t0 + 20);
        const pageStart = capText.textContent.trim();
        api.debug.seek(L.t0 + Math.max(20, L.narr - 200));
        const pageEnd = capText.textContent.trim();
        assert.ok(pageStart.length > 0 && pageStart.length < api.debug.cues[longIdx].cue.text.length, `${figureName}/${trackName}: expected paginated CC-off step panel`);
        assert.notEqual(pageStart, pageEnd, `${figureName}/${trackName}: expected CC-off page advance`);
        api.el.querySelector('.xp-btn-cc').click();
      }

      // Fullscreen toggle on root .xp.
      const bFull = api.el.querySelector('.xp-btn-full');
      assert.equal(bFull.hidden, false);
      bFull.click();
      assert.equal(harness.document.fullscreenElement, api.el);
      bFull.click();
      assert.equal(harness.document.fullscreenElement, null);
    } finally {
      if (savedAnime === undefined) delete globalThis.anime;
      else Object.defineProperty(globalThis, 'anime', savedAnime);
      harness.restore();
    }
  }
});

test('silu-curve moving pointer visits all narrated regions inside plot bounds and resets cleanly', async () => {
  const animeCandidates = [
    path.join(repoRoot, 'build/quality/docs-site-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
    path.join(repoRoot, 'tools/docs-site/build-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
  ];
  const animePath = animeCandidates.find((p) => fs.existsSync(p));
  assert.ok(animePath, 'animejs UMD bundle not found');
  const dataDir = path.join(repoRoot, 'tools/docs-site/data/explainer');
  const dataMap = {
    'explainer-trace': JSON.parse(fs.readFileSync(path.join(dataDir, 'trace.json'), 'utf8')),
    'explainer-storyboard': JSON.parse(fs.readFileSync(path.join(dataDir, 'storyboard.json'), 'utf8')),
    'explainer-narration': JSON.parse(fs.readFileSync(path.join(dataDir, 'narration.json'), 'utf8')),
    'explainer-glossary': JSON.parse(fs.readFileSync(path.join(dataDir, 'glossary.json'), 'utf8')),
    'explainer-audio-manifest': null,
  };
  const harness = createPlayerDomHarness({ viewportWidth: 1280, viewportHeight: 800 });
  const saved = ['anime', 'AnimeJS', 'self'].map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]);
  try {
    Object.defineProperty(globalThis, 'self', { value: globalThis, writable: true, configurable: true });
    vm.runInThisContext(fs.readFileSync(animePath, 'utf8'), { filename: 'anime.umd.min.js' });
    const mod = await import('../../../../docs-site/assets/figures/explainer-inference.js');
    const stage = new harness.FakeElement('div');
    const transcript = new harness.FakeElement('div');
    transcript.id = 'xp-transcript-inference';
    harness.byId.set('xp-transcript-inference', transcript);
    harness.bodyEl.append(stage, transcript);
    const siteCtx = {
      level: 'simple',
      theme: 'dark',
      reducedMotion: false,
      onLevelChange: () => () => {},
      onThemeChange: () => () => {},
      data: (key) => Promise.resolve(dataMap[key]),
    };
    const api = await mod.default(stage, siteCtx);
    await new Promise((resolve) => setTimeout(resolve, 40));

    for (const trackName of ['guided', 'expert']) {
      if (api.track !== trackName) api.setTrack(trackName);
      const idx = api.steps.findIndex((s) => s.id === 'silu-curve');
      assert.ok(idx >= 0, `${trackName}: silu-curve step missing`);
      const L = api.debug.layout[idx];
      assert.ok(L.anim > 6000 && L.anim <= L.narr, `${trackName}: silu-curve anim (${L.anim}) must include curve tour within narr (${L.narr})`);

      // At committed rest state, pointer is hidden.
      api.seekStep(idx);
      const ptr = api.el.querySelector('[data-ptr="silu"]');
      assert.ok(ptr, `${trackName}: moving SiLU pointer element missing`);
      assert.equal(parseFloat(ptr.style.opacity || '0'), 0, `${trackName}: pointer must hide at committed rest`);

      // Sample across the tour: pointer visits negative dip (x < 500) and positive >1 region (x > 900) inside plot [120..1000] x [230..800].
      const xs = [];
      const ys = [];
      for (let f = 0.25; f <= 0.88; f += 0.05) {
        api.debug.seek(L.t0 + L.anim * f);
        const dot = ptr.querySelector('.xs-dot');
        const op = parseFloat(ptr.style.opacity || '0');
        if (op > 0.5) {
          const cx = parseFloat(dot.getAttribute('cx'));
          const cy = parseFloat(dot.getAttribute('cy'));
          assert.ok(cx >= 120 && cx <= 1000, `${trackName}: pointer cx=${cx} outside plot`);
          assert.ok(cy >= 230 && cy <= 800, `${trackName}: pointer cy=${cy} outside plot`);
          xs.push(cx);
          ys.push(cy);
        }
      }
      assert.ok(xs.length >= 6, `${trackName}: expected visible pointer samples across silu-curve tour`);
      assert.ok(Math.min(...xs) < 460, `${trackName}: pointer must visit negative dip region (min cx=${Math.min(...xs)})`);
      assert.ok(Math.max(...xs) > 920, `${trackName}: pointer must visit positive >1 region (max cx=${Math.max(...xs)})`);
      assert.ok(Math.min(...ys) < 360, `${trackName}: pointer must climb above multiplier=1 (min cy=${Math.min(...ys)})`);
    }
  } finally {
    for (const [k, desc] of saved) {
      if (desc === undefined) delete globalThis[k];
      else Object.defineProperty(globalThis, k, desc);
    }
    harness.restore();
  }
});

test('training and optimizer scenes align Guided plain labels, g-misses largest bar pulse, loss-squares hold_ms, and long-step pacing', async () => {
  const animeCandidates = [
    path.join(repoRoot, 'build/quality/docs-site-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
    path.join(repoRoot, 'tools/docs-site/build-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
  ];
  const animePath = animeCandidates.find((p) => fs.existsSync(p));
  assert.ok(animePath, 'animejs UMD bundle not found');
  const dataDir = path.join(repoRoot, 'tools/docs-site/data/explainer');
  const dataMap = {
    'explainer-trace': JSON.parse(fs.readFileSync(path.join(dataDir, 'trace.json'), 'utf8')),
    'explainer-storyboard': JSON.parse(fs.readFileSync(path.join(dataDir, 'storyboard.json'), 'utf8')),
    'explainer-narration': JSON.parse(fs.readFileSync(path.join(dataDir, 'narration.json'), 'utf8')),
    'explainer-glossary': JSON.parse(fs.readFileSync(path.join(dataDir, 'glossary.json'), 'utf8')),
    'explainer-audio-manifest': null,
  };
  const harness = createPlayerDomHarness({ viewportWidth: 1280, viewportHeight: 800 });
  const saved = ['anime', 'AnimeJS', 'self'].map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]);
  try {
    Object.defineProperty(globalThis, 'self', { value: globalThis, writable: true, configurable: true });
    vm.runInThisContext(fs.readFileSync(animePath, 'utf8'), { filename: 'anime.umd.min.js' });
    const trMod = await import('../../../../docs-site/assets/figures/explainer-training.js');
    const stage = new harness.FakeElement('div');
    const transcript = new harness.FakeElement('div');
    transcript.id = 'xp-transcript-training';
    harness.byId.set('xp-transcript-training', transcript);
    harness.bodyEl.append(stage, transcript);
    const siteCtx = {
      level: 'simple',
      theme: 'dark',
      reducedMotion: false,
      onLevelChange: () => () => {},
      onThemeChange: () => () => {},
      data: (key) => Promise.resolve(dataMap[key]),
    };
    const api = await trMod.default(stage, siteCtx);
    await new Promise((resolve) => setTimeout(resolve, 40));

    // Guided training labels & titles.
    const gMem = api.steps.find((s) => s.id === 'g-memory');
    assert.equal(gMem.title, 'Keeping numbers for the way back');
    const fwdIdx = api.steps.findIndex((s) => s.id === 'forward');
    api.seekStep(fwdIdx);
    const cacheEl = api.el.querySelector('.xt-cache');
    assert.ok(cacheEl.textContent.includes('the numbers the way back will need'));
    assert.equal(cacheEl.parentNode.style.opacity, '0', 'Guided forward must keep activation cache hidden until g-memory');
    api.seekStep(fwdIdx + 1);
    assert.equal(cacheEl.parentNode.style.opacity, '1', 'Guided g-memory must show activation cache');

    // g-grad-zoom column headers in plain words.
    const gradZoomIdx = api.steps.findIndex((s) => s.id === 'g-grad-zoom');
    api.seekStep(gradZoomIdx);
    const colTexts = api.el.querySelectorAll('.xt-col').map((n) => n.textContent);
    assert.ok(colTexts.includes('number it saw') && colTexts.includes('blame') && colTexts.includes('share of blame'));

    // g-misses pulses bar index 1 (-1.4876, largest miss) instead of index 2 (-1.2901).
    const missesIdx = api.steps.findIndex((s) => s.id === 'g-misses');
    const missesLayout = api.debug.layout[missesIdx];
    api.debug.seek(missesLayout.t0 + 2520);
    const missLabels = api.el.querySelectorAll('.xt-val').filter((n) => n.textContent.startsWith('−1.'));
    const largest = missLabels.find((n) => n.textContent === '−1.4876');
    const second = missLabels.find((n) => n.textContent === '−1.2901');
    assert.ok(largest && second, 'expected miss bar value labels');
    assert.notEqual(largest.parentNode.getAttribute('transform'), largest.parentNode._home ? `translate(${largest.parentNode._home.x} ${largest.parentNode._home.y}) scale(1)` : '', 'largest miss bar (-1.4876) must pulse');
    assert.match(second.parentNode.getAttribute('transform') || '', /scale\(1\)/, 'second-largest bar (-1.2901) must stay at scale 1');

    // Guided g-race-recap shows all 5 chosen settings chips inside the scene without static dimmed overlay.
    const raceRecapIdx = api.steps.findIndex((s) => s.id === 'g-race-recap');
    api.seekStep(raceRecapIdx);
    const svgText = api.el.querySelector('.xp-svg').textContent;
    for (const setting of ['optimizer', 'learning rate', 'batch size', 'number of steps', 'weight decay']) {
      assert.ok(svgText.includes(setting), `g-race-recap scene missing setting chip: ${setting}`);
    }

    // Guided SGD uses "momentum" (not "momentum buffer"); Expert keeps "momentum buffer".
    api.el.querySelector('[data-opt="sgd"]').listeners.get('click')?.forEach((fn) => fn());
    const sgdMomG = api.steps.find((s) => s.id === 'sgd-momentum');
    assert.equal(sgdMomG.title, 'One memory: the momentum');
    api.seekStep(api.steps.indexOf(sgdMomG));
    assert.ok(!api.el.querySelector('.optim-cast').textContent.includes('momentum buffer'));
    api.setTrack('expert');
    const sgdMomE = api.steps.find((s) => s.id === 'sgd-momentum');
    assert.equal(sgdMomE.title, 'One memory: the momentum buffer');
    api.seekStep(api.steps.indexOf(sgdMomE));
    assert.ok(api.el.querySelector('.optim-cast').textContent.includes('momentum buffer'));

    // Expert training loss-squares carries hold_ms = 1800 from storyboard.json.
    const lossSqIdx = api.steps.findIndex((s) => s.id === 'loss-squares');
    assert.equal(api.debug.layout[lossSqIdx].hold, 1800);

    // Expert learn-limit stages pacing beats across its long narration without exceeding narrMs.
    const limitIdx = api.steps.findIndex((s) => s.id === 'learn-limit');
    assert.ok(api.debug.layout[limitIdx].anim > 20000 && api.debug.layout[limitIdx].anim <= api.debug.layout[limitIdx].narr);

    // Guided Muon uses plain words ("oval", "round", "stretches nearly even", "full precision and 8-bit"); Expert keeps technical terms.
    api.setTrack('guided');
    api.el.querySelector('[data-opt="muon"]').listeners.get('click')?.forEach((fn) => fn());
    assert.equal(api.steps.find((s) => s.id === 'muon-ellipse').title, 'A table turns a circle into an oval');
    assert.equal(api.steps.find((s) => s.id === 'muon-newton-schulz-1').title, 'First Newton–Schulz round');
    assert.equal(api.steps.find((s) => s.id === 'muon-newton-schulz-all').title, 'After five rounds: stretches nearly even');
    api.seekStep(api.steps.findIndex((s) => s.id === 'muon-newton-schulz-all'));
    const muonGuidedText = api.el.querySelector('.optim-muon').textContent;
    assert.ok(muonGuidedText.includes('stretches nearly even') && muonGuidedText.includes('round 5'));
    assert.ok(!muonGuidedText.includes('approximately orthogonal') && !muonGuidedText.includes('blockwise'));
    api.setTrack('expert');
    assert.equal(api.steps.find((s) => s.id === 'muon-ellipse').title, 'A matrix turns a circle into an ellipse');
    assert.equal(api.steps.find((s) => s.id === 'muon-newton-schulz-all').title, 'Approximately orthogonal');
    api.seekStep(api.steps.findIndex((s) => s.id === 'muon-newton-schulz-all'));
    assert.ok(api.el.querySelector('.optim-muon').textContent.includes('approximately orthogonal'));
  } finally {
    for (const [k, desc] of saved) {
      if (desc === undefined) delete globalThis[k];
      else Object.defineProperty(globalThis, k, desc);
    }
    harness.restore();
  }
});
