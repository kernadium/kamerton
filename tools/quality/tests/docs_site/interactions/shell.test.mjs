import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const initScript = readFileSync(new URL('../../../../docs-site/assets/init.js', import.meta.url), 'utf8');

/** Run the first-paint script against a minimal page and return the root element's state. */
function firstPaint({stored = {}, search = '', storageFails = false} = {}) {
  const attributes = new Map();
  const classes = new Set();
  const root = {
    classList: {add: name => classes.add(name)},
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
    document: {documentElement: root},
    localStorage,
    location: {search},
    URLSearchParams,
    window,
  });
  return {attributes: Object.fromEntries(attributes), classes: [...classes], site: window.KAMERTON};
}

test('should open at the Guided level when nothing was chosen before', () => {
  // Given: a first visit. When: the first-paint script runs. Then: Guided, no theme forced.
  assert.deepEqual(firstPaint().attributes, {'data-level-active': 'simple'});
});

test('should open at the stored level and theme when the reader chose them on another page', () => {
  // Given: Expert and the dark theme chosen earlier on any page of the site.
  const state = firstPaint({stored: {'kamerton-docs-level': 'expert', 'kamerton-docs-theme': 'dark'}});
  // Then: both are set on the root before anything is drawn.
  assert.deepEqual(state.attributes, {'data-theme': 'dark', 'data-level-active': 'expert'});
  assert.deepEqual(state.classes, ['js']);
});

test('should follow a shared link level when the address names one', () => {
  // Given: a stored Expert choice and a link that asks for the Guided level.
  const state = firstPaint({stored: {'kamerton-docs-level': 'expert'}, search: '?level=simple'});
  // Then: the link wins.
  assert.equal(state.attributes['data-level-active'], 'simple');
});

test('should still paint the Guided level when storage is blocked', () => {
  // Given: a browser that refuses storage (a private window or a page opened from disk).
  const state = firstPaint({storageFails: true});
  // Then: the page still opens, at the Guided level, with no theme forced.
  assert.deepEqual(state.attributes, {'data-level-active': 'simple'});
});

test('should prepare empty registries for data scripts and bundles when the page starts', () => {
  // Given / When: the first-paint script runs. Then: data, figures and labs have a home.
  const {site} = firstPaint();
  assert.deepEqual(Object.keys(site.data), []);
  assert.deepEqual(Object.keys(site.figures), []);
  assert.equal(site.labs, null);
});
