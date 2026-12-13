import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

import {
  formatNumber,
  renderCaption,
  resolvePointer,
  videoSteps,
  withMode,
} from '../../../../docs-site/assets/explainer/core.js';
import {
  inferenceModel,
  learningModel,
  storyOf,
  trainingModel,
} from '../../../../docs-site/assets/explainer/model.js';
import {
  NarrationData,
  loadNarration,
  resolveText,
} from '../../../../docs-site/assets/explainer/narration.js';
import { buildModel } from '../../../../docs-site/assets/explainer/optim/model.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '../../../../..');
const explainerDataDir = path.join(repoRoot, 'tools/docs-site/data/explainer');

const trace = JSON.parse(fs.readFileSync(path.join(explainerDataDir, 'trace.json'), 'utf8'));
const storyboard = JSON.parse(fs.readFileSync(path.join(explainerDataDir, 'storyboard.json'), 'utf8'));
const narration = JSON.parse(fs.readFileSync(path.join(explainerDataDir, 'narration.json'), 'utf8'));
const glossary = JSON.parse(fs.readFileSync(path.join(explainerDataDir, 'glossary.json'), 'utf8'));

test('core.js resolves pointers, formats numbers, switches precision, and renders every narration line', () => {
  assert.equal(resolvePointer({ a: [{ b: 42 }] }, '/a/0/b'), 42);
  assert.equal(formatNumber(-1.25, 3), '−1.250');
  assert.equal(formatNumber(0.28284273, 4), '0.2828');
  assert.equal(
    withMode('/inference/fp32/steps/output_projection/values/output/value/0/0', 'bf16'),
    '/inference/bf16/steps/output_projection/values/output/value/0/0',
  );
  assert.equal(
    withMode('/optimizers/muon/detail/1/blocks.00000000.up_projection.weight/scale', 'bf16'),
    '/optimizers/muon/detail/1/blocks.00000000.up_projection.weight/scale',
  );

  let lineCount = 0;
  for (const videos of Object.values(narration.tracks)) {
    for (const entries of Object.values(videos)) {
      for (const entry of entries) {
        const rendered = renderCaption(entry.text, trace);
        assert.ok(rendered.length > 0, `${entry.step}: empty rendered caption`);
        assert.ok(!rendered.includes('{{'), `${entry.step}: unresolved placeholder in ${rendered}`);
        assert.equal(resolveText(entry.text, trace), rendered);
        lineCount += 1;
      }
    }
  }
  assert.equal(lineCount, 154);

  const infSteps = videoSteps(storyboard, 'inference');
  const trainSteps = videoSteps(storyboard, 'training');
  assert.ok(infSteps.length > 10);
  assert.ok(trainSteps.length > 10);
});

test('model.js and optim/model.js decode canonical inference, training, learning, and muon_hybrid32 data', () => {
  const inf32 = inferenceModel(trace, 'fp32');
  const inf16 = inferenceModel(trace, 'bf16');
  const tr32 = trainingModel(trace, 'fp32');
  const story = storyOf(trace);
  const learning = learningModel(trace);
  const optimModel = buildModel(trace);

  assert.equal(inf32.storage, 'FP32');
  assert.equal(inf16.storage, 'BF16');
  assert.equal(story.rows.length, 2);
  assert.equal(tr32.loss.count, 4);
  assert.equal(learning.grid.cols * learning.grid.rows, learning.grid.after.length);

  assert.equal(optimModel.muon.provenance, 'canonical-reference');
  assert.ok(Math.abs(optimModel.muon.scale - 0.28284273) < 1e-6);
  assert.equal(optimModel.muon.iterates.length, 6);
  assert.equal(optimModel.race.length, 4);
});

test('narration.js degrades cleanly without audio manifest and builds local self-hosted audio URLs with manifest', async () => {
  const silent = await loadNarration({ narration, glossary, storyboard, manifest: null });
  assert.equal(silent.hasText, true);
  assert.equal(silent.hasAudio, false);
  assert.equal(silent.credit(), null);
  assert.equal(silent.clip('guided', ['inference'], ['title']), null);

  const sampleText = renderCaption(narration.tracks.guided.inference[0].text, trace);
  const textSha = crypto.createHash('sha256').update(sampleText, 'utf8').digest('hex');
  const manifest = {
    schema: 'kamerton.docs-explainer-audio/v1',
    voice: 'af_heart',
    model: 'Kokoro-82M (test)',
    model_license: 'Apache-2.0',
    tracks: {
      guided: {
        inference: {
          title: {
            file: 'guided/inference/title.mp3',
            duration_ms: 8590,
            sha256: 'a'.repeat(64),
            text_sha256: textSha,
            words: [{ text: 'Should', start_ms: 100, end_ms: 213 }],
          },
        },
      },
    },
  };
  const narrated = new NarrationData({ narration, glossary, storyboard, manifest });
  assert.equal(narrated.hasAudio, true);
  const clip = narrated.clip('guided', ['inference'], ['title']);
  assert.equal(clip.url, 'assets/explainer/audio/guided/inference/title.mp3');
  assert.ok(!clip.url.startsWith('http') && !clip.url.startsWith('blob:'));
  assert.deepEqual(narrated.credit(), {
    voice: 'af_heart',
    model: 'Kokoro-82M (test)',
    license: 'Apache-2.0',
  });
});

function createDomHarness() {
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

  class FakeElement {
    constructor(tagName) {
      this.tagName = String(tagName);
      this.nodeType = 1;
      this.attrs = new Map();
      this.children = [];
      this.parentNode = null;
      this.listeners = new Map();
      this.hidden = false;
      this.tabIndex = 0;
      this.value = '';
      this.title = '';
      this.style = {
        opacity: '',
        display: '',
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
    get isConnected() { return true; }
    get childElementCount() { return this.children.length; }
    get firstElementChild() { return this.children[0] || null; }
    get className() { return this.attrs.get('class') || ''; }
    set className(val) { this.classList.load(val); this.attrs.set('class', String(val || '')); }
    get id() { return this.attrs.get('id') || ''; }
    set id(val) { this.attrs.set('id', String(val)); }
    get textContent() { return this._text || this.children.map((ch) => ch.textContent).join(''); }
    set textContent(val) { this._text = String(val ?? ''); this._html = ''; this.children = []; }
    get innerHTML() { return this._html || this._text; }
    set innerHTML(val) { this._html = String(val ?? ''); this._text = this._html.replace(/<[^>]+>/g, ''); this.children = []; }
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
    replaceChildren(...nodes) { this.children = []; this._text = ''; this._html = ''; this.append(...nodes); }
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
    focus() {}
    scrollIntoView() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: 960, height: 540, right: 960, bottom: 540 }; }
    getBBox() { return { x: 0, y: 0, width: 100, height: 24 }; }
    getTotalLength() { return 100; }
    getPointAtLength() { return { x: 0, y: 0 }; }
    getContext() { return { font: '', measureText: (text) => ({ width: String(text || '').length * 8 }) }; }
    matches(selector) {
      const cleaned = selector.replace(/^:scope\s*>\s*/, '').trim();
      if (cleaned.startsWith('.')) return this.classList.contains(cleaned.slice(1).split(/[[\s.:]/)[0]);
      if (cleaned.startsWith('[')) {
        const match = /^\[([^=\]]+)(?:="([^"]*)")?\]$/.exec(cleaned);
        if (!match) return false;
        return match[2] === undefined ? this.attrs.has(match[1]) : this.attrs.get(match[1]) === match[2];
      }
      return this.tagName.toLowerCase() === cleaned.toLowerCase();
    }
    querySelectorAll(selector) {
      const parts = selector.split(',').map((part) => part.trim());
      const out = [];
      const walk = (node) => {
        for (const child of node.children) {
          if (parts.some((part) => child.matches(part))) out.push(child);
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

  class FakeSVGElement extends FakeElement {}
  const audioInstances = [];
  class FakeAudio {
    constructor() {
      this.src = '';
      this.preload = '';
      this.paused = true;
      this.seeking = false;
      this.currentTime = 0;
      this.volume = 1;
      this.playbackRate = 1;
      this.defaultPlaybackRate = 1;
      this.readyState = 4;
      this.duration = 8.59;
      audioInstances.push(this);
    }
    play() { this.paused = false; return Promise.resolve(); }
    pause() { this.paused = true; }
    addEventListener() {}
  }

  const byId = new Map();
  const rootEl = new FakeElement('html');
  const bodyEl = new FakeElement('body');
  const headEl = new FakeElement('head');
  const document = {
    documentElement: rootEl,
    body: bodyEl,
    head: headEl,
    hidden: false,
    activeElement: null,
    fonts: { ready: Promise.resolve() },
    createElement(tag) { return new FakeElement(tag); },
    createElementNS(_, tag) { return new FakeSVGElement(tag); },
    getElementById(id) { return byId.get(id) || null; },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    addEventListener() {},
    removeEventListener() {},
  };

  class FakeNodeList {}
  class FakeHTMLCollection {}
  const errors = [];
  const fakeConsole = {
    error: (...args) => errors.push(args.map(String).join(' ')),
    warn: () => {},
  };

  const sandbox = {
    console: fakeConsole,
    setTimeout,
    clearTimeout,
    URL,
    TextEncoder,
    Uint8Array,
    crypto: globalThis.crypto,
    performance: { now: () => 0 },
    requestAnimationFrame: () => 0,
    cancelAnimationFrame: () => {},
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    getComputedStyle: () => ({ getPropertyValue: () => '', font: '16px Inter' }),
    addEventListener: () => {},
    removeEventListener: () => {},
    dispatchEvent: () => {},
    location: { href: 'http://127.0.0.1/watch-inference.html', hash: '', protocol: 'http:', origin: 'http://127.0.0.1' },
    history: { replaceState() {} },
    localStorage: { getItem: () => null, setItem() {} },
    document,
    Node: FakeElement,
    Element: FakeElement,
    HTMLElement: FakeElement,
    SVGElement: FakeSVGElement,
    NodeList: FakeNodeList,
    HTMLCollection: FakeHTMLCollection,
    Audio: FakeAudio,
    KAMERTON: { data: {}, figures: {}, labs: null },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  return { sandbox, FakeElement, byId, audioInstances, errors };
}

test('built classic bundles mount watch-inference and watch-training cleanly in Node VM with local audio', async () => {
  const builtDir = path.join(repoRoot, 'build/docs-site-audio');
  const hasBuiltSite = fs.existsSync(path.join(builtDir, 'watch-inference.html'));
  const sampleClipText = renderCaption(narration.tracks.guided.inference[0].text, trace);
  const sampleTrainText = renderCaption(narration.tracks.guided.training[0].text, trace);
  const fallbackManifest = {
    schema: 'kamerton.docs-explainer-audio/v1',
    voice: 'af_heart',
    model: 'Kokoro-82M (test)',
    model_license: 'Apache-2.0',
    tracks: {
      guided: {
        inference: {
          title: {
            file: 'guided/inference/title.mp3',
            duration_ms: 8590,
            sha256: 'a'.repeat(64),
            text_sha256: crypto.createHash('sha256').update(sampleClipText, 'utf8').digest('hex'),
            words: [{ text: 'Should', start_ms: 100, end_ms: 213 }],
          },
        },
        training: {
          title: {
            file: 'guided/training/title.mp3',
            duration_ms: 7200,
            sha256: 'b'.repeat(64),
            text_sha256: crypto.createHash('sha256').update(sampleTrainText, 'utf8').digest('hex'),
            words: [{ text: 'Training', start_ms: 100, end_ms: 300 }],
          },
        },
      },
    },
  };

  for (const [pageName, figureName, transcriptId, expectOptim] of [
    ['watch-inference.html', 'explainer-inference', 'xp-transcript-inference', false],
    ['watch-training.html', 'explainer-training', 'xp-transcript-training', true],
  ]) {
    const { sandbox, FakeElement, byId, audioInstances, errors } = createDomHarness();
    let mountFn;
    let restoreGlobals = null;
    if (hasBuiltSite) {
      const html = fs.readFileSync(path.join(builtDir, pageName), 'utf8');
      const scriptMatches = [...html.matchAll(/<script src="([^"]+)"><\/script>/g)].map((m) => m[1]);
      const pageScripts = scriptMatches.filter((src) => !src.startsWith('assets/init.') && !src.startsWith('assets/site.'));
      assert.ok(pageScripts.some((src) => src.startsWith('assets/vendor/anime.')), `${pageName}: missing anime vendor script`);
      assert.ok(pageScripts.some((src) => src.includes('explainer-trace')), `${pageName}: missing trace data script`);
      assert.ok(pageScripts.some((src) => src.includes('explainer-audio-manifest')), `${pageName}: missing audio manifest script`);
      const context = vm.createContext(sandbox);
      for (const rel of pageScripts) {
        vm.runInContext(fs.readFileSync(path.join(builtDir, rel), 'utf8'), context, { filename: rel });
      }
      mountFn = sandbox.KAMERTON.figures[figureName];
    } else {
      const animeCandidates = [
        path.join(repoRoot, 'build/quality/docs-site-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
        path.join(repoRoot, 'tools/docs-site/build-tools/node_modules/animejs/dist/bundles/anime.umd.min.js'),
      ];
      const animePath = animeCandidates.find((p) => fs.existsSync(p));
      assert.ok(animePath, 'animejs UMD bundle not found in node_modules');
      const context = vm.createContext(sandbox);
      vm.runInContext(fs.readFileSync(animePath, 'utf8'), context, { filename: 'anime.umd.min.js' });
      const keys = [
        'document', 'window', 'anime', 'Node', 'Element', 'HTMLElement', 'SVGElement',
        'NodeList', 'HTMLCollection', 'Audio', 'matchMedia', 'getComputedStyle',
        'addEventListener', 'removeEventListener', 'dispatchEvent',
        'localStorage', 'location', 'history', 'requestAnimationFrame', 'cancelAnimationFrame',
      ];
      const saved = Object.fromEntries(keys.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
      for (const k of keys) {
        Object.defineProperty(globalThis, k, { value: sandbox[k], writable: true, configurable: true });
      }
      restoreGlobals = () => {
        for (const k of keys) {
          if (saved[k] === undefined) delete globalThis[k];
          else Object.defineProperty(globalThis, k, saved[k]);
        }
      };
      sandbox.KAMERTON.data = {
        'explainer-trace': trace,
        'explainer-storyboard': storyboard,
        'explainer-narration': narration,
        'explainer-glossary': glossary,
        'explainer-audio-manifest': fallbackManifest,
      };
      const mod = await import(`../../../../docs-site/assets/figures/${figureName}.js`);
      mountFn = mod.default;
    }
    try {
      assert.equal(typeof mountFn, 'function', `${pageName}: figure mount function missing`);

      const stage = new FakeElement('div');
      const transcript = new FakeElement('div');
      transcript.id = transcriptId;
      byId.set(transcriptId, transcript);

      let level = 'simple';
      const levelListeners = new Set();
      const siteCtx = {
        get level() { return level; },
        onLevelChange: (fn) => { levelListeners.add(fn); return () => levelListeners.delete(fn); },
        get theme() { return 'dark'; },
        onThemeChange: () => () => {},
        get reducedMotion() { return false; },
        data: (key) => Promise.resolve(sandbox.KAMERTON.data[key]),
      };

      const player = await mountFn(stage, siteCtx);
      await new Promise((resolve) => setTimeout(resolve, 40));

      assert.equal(player.track, 'guided');
      assert.ok(player.steps.length > 10, `${pageName}: expected guided steps`);
      assert.equal(player.el.dataset.narration, 'audio', `${pageName}: expected audio narration mode`);
      assert.ok(transcript.innerHTML.includes('xp-tr-n'), `${pageName}: transcript should render step buttons`);

      // Scrub forward and switch to Expert track.
      player.seekStep(2);
      assert.equal(player.index, 2);
      player.setTrack('expert');
      assert.equal(player.track, 'expert');
      assert.ok(player.steps.length > 5, `${pageName}: expected expert steps`);

      // Start playback and verify local self-hosted MP3 clip URL resolves cleanly.
      player.setTrack('guided');
      player.seekStep(0);
      player.play();
      const activeClip = player.debug.layout[0].clip;
      assert.ok(activeClip, `${pageName}: expected active audio clip`);
      const audioEl = audioInstances.find((inst) => inst.src.includes('assets/explainer/audio/'));
      assert.ok(audioEl, `${pageName}: expected <audio> element bound to local audio URL`);
      assert.ok(!audioEl.src.startsWith('http') && !audioEl.src.startsWith('blob:'));
      if (hasBuiltSite) {
        assert.ok(fs.existsSync(path.join(builtDir, audioEl.src)), `${pageName}: staged MP3 missing: ${audioEl.src}`);
      }
      player.pause();

      if (expectOptim) {
        const muonBtn = player.el.querySelector('[data-opt="muon"]');
        assert.ok(muonBtn, 'watch-training: missing Muon optimizer button');
        muonBtn.listeners.get('click')?.forEach((fn) => fn());
        assert.equal(player.video.sequence, 'muon');
        player.setTrack('expert');
        assert.ok(player.steps.some((step) => step.id === 'muon-scale'));
      }
      assert.deepEqual(errors, [], `${pageName}: unexpected console.error: ${errors.join('; ')}`);
    } finally {
      if (restoreGlobals) restoreGlobals();
    }
  }
});
