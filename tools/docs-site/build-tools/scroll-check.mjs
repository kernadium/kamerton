// Scroll-through check of a built site: no sticky or fixed element may lie over page content,
// no viewport (including 360 and 390 px phones) may scroll sideways, and no open menu or popover
// may extend outside the viewport.
// Usage: node scroll-check.mjs <built site folder> [--shots <folder>] [--shoot <page.html>] [page ...]
// Every page is scrolled from top to bottom in steps of 80% of the window, at 1440, 1024, 768,
// 390 and 360 px wide, in the light and the dark theme. At every step, each visible sticky or fixed
// element is compared with the content blocks of the page (tables, figures, drawings, headings,
// code, paragraphs and the calculator's cards). Horizontal overflow (scrollWidth > clientWidth),
// clipped header controls, and open header menus or popovers with an edge outside the viewport all
// fail the check. The site header is chrome by design and is skipped from overlap checks. The
// calculator's summary bar is chrome too, under its own rules: it may show only while every readout
// card is scrolled out of view and the calculator runs past the bottom of the window, inside the
// calculator's column, at most 64 px high. With --shots, the window is saved at every step of the --shoot pages
// (the calculator by default). A block is compared by the part a reader can see, so a wide table
// clipped by its scroll box counts only where it shows. Prints one line per finding and exits
// non-zero on any, and also when a figure did not mount, so an empty page cannot pass.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { launchBrowser } from './browser-cdp.mjs';

const argv = process.argv.slice(2);
const option = (name) => { const at = argv.indexOf(name); return at < 0 ? null : argv.splice(at, 2)[1]; };
const shots = option('--shots');
const shoot = new Set([option('--shoot') || 'model-calculator.html']);
const [site, ...wanted] = argv;
const root = path.resolve(site);
const pages = wanted.length ? wanted : fs.readdirSync(root).filter((name) => name.endsWith('.html')).sort();
const VIEWS = [[1440, 900], [1024, 768], [768, 1024], [390, 844], [360, 800]].flatMap(([width, height]) => ['light', 'dark'].map((theme) => ({ width, height, theme })));
if (shots) fs.mkdirSync(shots, { recursive: true });

const browser = await launchBrowser({ prefix: 'docs-scroll-', extraArgs: ['--hide-scrollbars'] });

// Runs in the page after each scroll: every finding as text.
const PROBE = `(async () => {
  await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
  const header = document.querySelector('.site-header');
  const top = header ? header.getBoundingClientRect().bottom : 0;
  const name = (e) => (e.className && typeof e.className === 'string' ? e.tagName.toLowerCase() + '.' + e.className.trim().split(/\\s+/)[0] : e.tagName.toLowerCase());
  const shown = (e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth; };
  // The part of a block a reader can see: a wide table inside a scroll box is clipped by it.
  const visible = (e) => {
    const r = e.getBoundingClientRect();
    let [left, top, right, bottom] = [r.left, r.top, r.right, r.bottom];
    for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) {
      const s = getComputedStyle(p);
      if (s.overflowX === 'visible' && s.overflowY === 'visible') continue;
      const c = p.getBoundingClientRect();
      left = Math.max(left, c.left); top = Math.max(top, c.top); right = Math.min(right, c.right); bottom = Math.min(bottom, c.bottom);
    }
    return { left, top, right, bottom };
  };
  // Pinned against vertical scrolling: fixed, or sticky with a top or bottom offset. A table
  // cell held only at the left edge of its own scroll box does not move over other content.
  const pinnedStyle = (s) => s.position === 'fixed' || (s.position === 'sticky' && (s.top !== 'auto' || s.bottom !== 'auto'));
  const pinned = [...document.querySelectorAll('body *')].filter((e) => pinnedStyle(getComputedStyle(e)) && shown(e) && !header?.contains(e));
  const blocks = [...document.querySelectorAll('main :is(table, figure, svg, h2, h3, canvas, pre, p, .cfg-card)')].filter(shown);
  const out = [];
  if (document.documentElement.scrollWidth > document.documentElement.clientWidth) {
    out.push('horizontal overflow: scrollWidth ' + document.documentElement.scrollWidth + ' > clientWidth ' + document.documentElement.clientWidth);
  }
  if (header) {
    for (const control of header.querySelectorAll('a, button')) {
      const r = control.getBoundingClientRect();
      const s = getComputedStyle(control);
      if (r.width <= 0 || r.height <= 0 || s.visibility === 'hidden') continue;
      if (r.left < -1 || r.right > innerWidth + 1) {
        out.push('header control outside viewport: ' + name(control) + ' [' + Math.round(r.left) + ', ' + Math.round(r.right) + ']');
      }
    }
  }
  for (const overlay of document.querySelectorAll('[data-code-switch-panel]:not([hidden]), [role="tooltip"]:not([hidden]), dialog[open]')) {
    const r = overlay.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) continue;
    if (r.left < -1 || r.right > innerWidth + 1 || r.top < -1 || r.bottom > innerHeight + 1) {
      out.push('open overlay outside viewport: ' + name(overlay) + ' [' + Math.round(r.left) + ', ' + Math.round(r.top) + ', ' + Math.round(r.right) + ', ' + Math.round(r.bottom) + ']');
    }
  }
  for (const s of pinned) {
    const r = s.getBoundingClientRect();
    if (s.classList.contains('cfg-pinned')) {
      const area = s.closest('.cfg').getBoundingClientRect();
      const cards = [...s.closest('.cfg').querySelectorAll('.cfg-readouts .cfg-card')].map((card) => card.getBoundingClientRect());
      if (cards.some((card) => card.bottom > top + 1 && card.top < innerHeight - 1)) out.push('summary bar shown while a readout card is in view');
      if (area.bottom <= innerHeight) out.push('summary bar shown after the calculator ends');
      if (r.left < area.left - 1 || r.right > area.right + 1) out.push('summary bar wider than the calculator');
      if (r.height > 64) out.push('summary bar taller than 64 px: ' + Math.round(r.height));
      continue;
    }
    for (const o of blocks) {
      if (s.contains(o) || o.contains(s)) continue;
      const q = visible(o);
      const x = Math.min(r.right, q.right) - Math.max(r.left, q.left);
      const y = Math.min(r.bottom, q.bottom) - Math.max(r.top, q.top);
      if (x > 4 && y > 4) out.push(name(s) + ' over ' + name(o) + ' ' + Math.round(x) + 'x' + Math.round(y));
    }
  }
  return [...new Set(out)];
})()`;

async function check(view) {
  const tab = await browser.openTab();
  const { page, evaluate } = tab;
  await page('Emulation.setDeviceMetricsOverride', { width: view.width, height: view.height, deviceScaleFactor: 1, mobile: view.width < 600 });
  await page('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: view.theme }] });
  const findings = [];
  try {
    for (const name of pages) {
      await tab.navigate(pathToFileURL(path.join(root, name)).href, { pollMs: 50 });
      await evaluate(`new Promise((done) => { const t = Date.now(); const wait = () => ([...document.querySelectorAll('.figure-stage[data-figure]')].every((s) => s.classList.contains('is-mounted') || s.classList.contains('is-error')) || Date.now() - t > 3000 ? done() : setTimeout(wait, 50)); wait(); })`);
      // A figure that did not mount would make every check below pass on an empty page.
      const unmounted = await evaluate(`[...document.querySelectorAll('.figure-stage[data-figure]')].filter((s) => !s.classList.contains('is-mounted')).map((s) => s.dataset.figure)`);
      for (const figure of unmounted) findings.push(`${view.width}x${view.height} ${view.theme} ${name}: figure ${figure} did not mount`);
      const POPOVER_PROBE = `(async () => {
        const out = [];
        const toggle = document.querySelector('[data-code-switch-toggle]');
        const menu = document.querySelector('[data-code-switch-panel]');
        if (toggle && menu) {
          toggle.click();
          await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
          if (!menu.hidden) {
            const r = menu.getBoundingClientRect();
            if (r.left < -1 || r.right > innerWidth + 1 || r.top < -1 || r.bottom > innerHeight + 1) {
              out.push('code-switch menu outside viewport: [' + Math.round(r.left) + ', ' + Math.round(r.top) + ', ' + Math.round(r.right) + ', ' + Math.round(r.bottom) + '] in ' + innerWidth + 'x' + innerHeight);
            }
            toggle.click();
            await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
          }
        }
        return out;
      })()`;
      for (const finding of await evaluate(POPOVER_PROBE)) findings.push(`${view.width}x${view.height} ${view.theme} ${name} popover: ${finding}`);
      const height = await evaluate('document.documentElement.scrollHeight');
      const steps = [];
      for (let y = 0; y < height; y += Math.round(view.height * 0.8)) steps.push(y);
      for (const [index, y] of steps.entries()) {
        await evaluate(`window.scrollTo({ top: ${y}, behavior: 'instant' })`);
        const at = await evaluate('Math.round(scrollY)');
        for (const finding of await evaluate(PROBE)) findings.push(`${view.width}x${view.height} ${view.theme} ${name} scroll ${at}: ${finding}`);
        if (shots && shoot.has(name)) {
          const image = await page('Page.captureScreenshot', { format: 'png' });
          const file = `${name.replace(/\.html$/, '').replaceAll('/', '-')}-${view.width}-${view.theme}-${String(index).padStart(2, '0')}-y${at}.png`;
          fs.writeFileSync(path.join(shots, file), Buffer.from(image.data, 'base64'));
        }
      }
    }
  } finally {
    await tab.close();
  }
  return findings;
}

let findings = [];
try {
  findings = (await Promise.all(VIEWS.map(check))).flat();
} finally {
  await browser.close();
}
for (const finding of findings) console.log('FAIL ' + finding);
console.log(`${pages.length} pages x ${VIEWS.length} views scrolled; ${findings.length} findings`);
process.exit(findings.length ? 1 : 0);
