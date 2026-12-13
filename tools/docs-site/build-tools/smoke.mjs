// Browser smoke test of a built site, opened from disk (file://) or served over HTTP.
// Usage: node smoke.mjs <built site folder> <file|http> [page ...]
// Checks on every page: no script error, the sidebar and its current page, the reading level set
// before first paint and kept across pages, search from the keyboard, every figure mounted and
// every lab without an error. Prints one line per page and exits non-zero on any failure.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { launchBrowser, sleep, startStaticServer } from './browser-cdp.mjs';
import { checkPhoto } from './photo-check.mjs';

const [site, mode = 'file', ...wanted] = process.argv.slice(2);
const root = path.resolve(site);
const pages = wanted.length ? wanted : fs.readdirSync(root).filter((name) => name.endsWith('.html')).sort();
const photoPage = 'assets/photographic-memory/index.html';
if (!wanted.length && fs.existsSync(path.join(root, photoPage))) pages.push(photoPage);

let server = null;
const requests = [];
let base = pathToFileURL(root + path.sep).href;
if (mode === 'http') {
  server = await startStaticServer(root, { onRequest: (method, url) => requests.push([method, url]) });
  base = server.base;
}

const browser = await launchBrowser({ prefix: 'docs-smoke-' });
const tab = await browser.openTab({ log: true });
const { page, evaluate, key, errorsSince } = tab;
const open = (name) => tab.navigate(base + name, { pollMs: 100, settleMs: 600 });

let failures = 0;
let first = true;
try {
  for (const name of pages) {
    const start = await open(name);
    if (name === photoPage) {
      try {
        const live = mode === 'http' && fs.existsSync(path.join(root, 'assets/photographic-memory/engine.wasm'));
        await checkPhoto({ evaluate, page, sleep, live, requests, errors: () => errorsSince(start) });
        console.log('ok   ' + name + ' ' + (live ? 'live' : 'static'));
      } catch (error) { failures++; console.error('FAIL ' + name + ' ' + error.message); }
      continue;
    }
    const result = await evaluate(`(() => {
      const stages = [...document.querySelectorAll('.figure-stage[data-figure]')];
      return {
        level: document.documentElement.dataset.levelActive,
        sidebarLinks: document.querySelectorAll('#sidebar a').length,
        current: document.querySelectorAll('#sidebar a[aria-current="page"]').length,
        figures: stages.length,
        mounted: stages.filter((stage) => stage.classList.contains('is-mounted')).length,
        labErrors: document.querySelectorAll('[data-lab][data-status="error"]').length,
        modules: document.querySelectorAll('script[type="module"]').length,
        interFont: document.fonts.check('16px Inter'),
      };
    })()`);
    const problems = [];
    if (!result.sidebarLinks || result.current !== 1) problems.push('sidebar');
    if (result.mounted !== result.figures) problems.push(`figures ${result.mounted}/${result.figures}`);
    if (result.labErrors) problems.push(`labs with errors ${result.labErrors}`);
    if (result.modules) problems.push('module script');
    if (first) {
      // The level switch: choose Expert, then the next page must open at Expert before it paints.
      await evaluate(`document.querySelector('[data-level-choice="expert"]').click()`);
      if ((await evaluate('document.documentElement.dataset.levelActive')) !== 'expert') problems.push('level switch');
      await key('keyDown', { key: 'k', code: 'KeyK', modifiers: 2, windowsVirtualKeyCode: 75 });
      await key('keyUp', { key: 'k', code: 'KeyK', modifiers: 2, windowsVirtualKeyCode: 75 });
      await sleep(200);
      await page('Input.insertText', { text: 'q8 state' });
      await sleep(800);
      const search = await evaluate(`({ open: document.querySelector('[data-search-dialog]').open,
        hits: document.querySelectorAll('[data-search-results] [role="option"]').length,
        synonym: document.querySelectorAll('[data-search-results] .sr-synonym').length })`);
      if (!search.open || !search.hits) problems.push(`search ${JSON.stringify(search)}`);
      result.search = search;
    } else if (result.level !== 'expert') problems.push(`level not kept: ${result.level}`);
    const errors = errorsSince(start);
    if (errors.length) problems.push(`errors: ${errors.join(' | ').slice(0, 300)}`);
    failures += problems.length ? 1 : 0;
    console.log(`${problems.length ? 'FAIL' : 'ok  '} ${name} ${JSON.stringify(result)}${problems.length ? ' ' + problems.join('; ') : ''}`);
    first = false;
  }
} finally {
  await browser.close();
  server?.close();
}
console.log(`${pages.length - failures} of ${pages.length} pages passed (${mode})`);
process.exit(failures ? 1 : 0);
