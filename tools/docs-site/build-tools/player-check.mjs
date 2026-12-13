// Real-Chromium browser check for the shared explainer player on watch-inference and watch-training.
// Usage: node tools/docs-site/build-tools/player-check.mjs <built site folder> [page ...]
// Checks across all guide widths (1440, 1024, 768, 390, 360), light & dark themes, Guided & Expert tracks:
//   1. Exact geometric center trusted click on .xp-big starts and keeps playback.
//   2. Zero layout shift (<= 0.5 px) of content below the player across start card, playback,
//      short/long steps, CC toggles, subtitle size toggles, and scrubber hovers (including docked .xp-sub).
//   3. Timeline tooltip (.xp-tip) stays strictly inside scrubber and viewport bounds horizontally and
//      vertically (flipping below the track when scrolled near the top) without shifting layout.
//   4. Fixed caption/subtitle height across empty, short, and long steps with max-2-line timed paging.
//   5. Real trusted-click fullscreen enter & exit with captions and controls visible, plus hidden button
//      when fullscreenEnabled is false.
import path from 'node:path';
import { launchBrowser, sleep, startStaticServer } from './browser-cdp.mjs';

const [site, ...wanted] = process.argv.slice(2);
if (!site) {
  console.error('Usage: node player-check.mjs <built site folder> [page ...]');
  process.exit(2);
}
const root = path.resolve(site);
const pages = wanted.length ? wanted : ['watch-inference.html', 'watch-training.html'];
const VIEWS = [[1440, 900], [1024, 768], [768, 1024], [390, 844], [360, 800]]
  .flatMap(([width, height]) => ['light', 'dark'].map((theme) => ({ width, height, theme, mobile: width < 600 })));
const TRACKS = ['guided', 'expert'];

const WAIT_READY = `new Promise((done) => {
  const deadline = Date.now() + 8000;
  const wait = () => {
    const xp = document.querySelector('.xp');
    if ((xp && xp.dataset.ready === '1') || Date.now() > deadline) done();
    else setTimeout(wait, 50);
  };
  wait();
})`;

async function checkTrack(tab, pageName, view, track) {
  const { evaluate, moveMouse, clickAt } = tab;
  const evalStrict = (expr) => evaluate(expr, { throwOnException: true });
  const findings = [];
  const label = `${pageName} [${view.width}x${view.height} ${view.theme} ${track}]`;

  await evalStrict(`(() => {
    const stage = document.querySelector('.figure-stage[data-figure]');
    const api = stage && stage._xp;
    if (!api) throw new Error('player did not mount');
    api.stop();
    if (api.track !== ${JSON.stringify(track)}) api.setTrack(${JSON.stringify(track)});
    if (document.querySelector('.xp').dataset.cc !== 'on') document.querySelector('.xp-btn-cc').click();
    api.stop();
    document.querySelector('.xp-screen').scrollIntoView({ block: 'center', behavior: 'instant' });
  })()`);
  await sleep(100);

  // 1. Start-card baseline geometry & exact geometric center trusted click on .xp-big.
  const startGeom = await evalStrict(`(() => {
    const xp = document.querySelector('.xp');
    const big = xp.querySelector('.xp-big');
    const r = big.getBoundingClientRect();
    const cx = r.left + r.width / 2;
    const cy = r.top + r.height / 2;
    const hit = document.elementFromPoint(cx, cy);
    const anchor = document.getElementById('transcript');
    const sub = xp.querySelector('.xp-sub');
    const cap = xp.querySelector('.xp-caption');
    return {
      cx, cy,
      hitInsideBig: !!(hit && big.contains(hit)),
      hitTag: hit ? hit.tagName + '.' + (hit.className?.baseVal ?? hit.className ?? '') : null,
      hasCover: xp.classList.contains('has-cover'),
      subHiddenAttr: sub.hasAttribute('hidden'),
      anchorY: anchor.getBoundingClientRect().top + window.scrollY,
      subH: sub.getBoundingClientRect().height,
      capH: cap.getBoundingClientRect().height,
      overflowX: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
    };
  })()`);
  if (!startGeom.hasCover) findings.push('start card missing has-cover before play');
  if (startGeom.subHiddenAttr) findings.push('.xp-sub must not carry the HTML hidden attribute');
  if (!startGeom.hitInsideBig) findings.push(`center hit target was ${startGeom.hitTag}, not .xp-big`);

  const baseAnchorY = startGeom.anchorY;
  const baseSubH = startGeom.subH;
  const baseCapH = startGeom.capH;
  const checkLayout = (phase, snap) => {
    if (Math.abs(snap.anchorY - baseAnchorY) > 0.5) {
      findings.push(`layout shift at ${phase}: anchorY delta ${(snap.anchorY - baseAnchorY).toFixed(2)}px`);
    }
    if (snap.subH !== undefined && Math.abs(snap.subH - baseSubH) > 0.5) {
      findings.push(`.xp-sub height shift at ${phase}: ${baseSubH.toFixed(2)} -> ${snap.subH.toFixed(2)}px`);
    }
    if (Math.abs(snap.capH - baseCapH) > 0.5) {
      findings.push(`caption panel height shift at ${phase}: ${(snap.capH - baseCapH).toFixed(2)}px`);
    }
    if (snap.overflowX > 0) {
      findings.push(`horizontal overflow at ${phase}: +${snap.overflowX}px`);
    }
  };
  checkLayout('start-card', startGeom);

  await clickAt(startGeom.cx, startGeom.cy);
  await sleep(250);
  const afterClick = await evalStrict(`(() => {
    const stage = document.querySelector('.figure-stage[data-figure]');
    const xp = document.querySelector('.xp');
    const state = stage._xp.debug.state();
    const anchor = document.getElementById('transcript');
    return {
      playing: state.playing,
      hasCover: xp.classList.contains('has-cover'),
      isPlayingCls: xp.classList.contains('is-playing'),
      anchorY: anchor.getBoundingClientRect().top + window.scrollY,
      subH: xp.querySelector('.xp-sub').getBoundingClientRect().height,
      capH: xp.querySelector('.xp-caption').getBoundingClientRect().height,
      overflowX: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
    };
  })()`);
  if (!afterClick.playing || afterClick.hasCover || !afterClick.isPlayingCls) {
    findings.push(`center click failed to start/stay playing: ${JSON.stringify(afterClick)}`);
  }
  checkLayout('after-center-play', afterClick);

  // 2 & 4. Step through shortest/longest steps across CC ON/OFF and subtitle sizes, verifying 2-line paging.
  const stepSummary = await evalStrict(`(async () => {
    const raf2 = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const stage = document.querySelector('.figure-stage[data-figure]');
    const api = stage._xp;
    const xp = document.querySelector('.xp');
    const anchor = document.getElementById('transcript');
    const sub = xp.querySelector('.xp-sub');
    const subBox = xp.querySelector('.xp-sub-box');
    const cap = xp.querySelector('.xp-caption');
    const capText = xp.querySelector('.xp-cap-text');
    const cues = api.debug.cues;
    const layout = api.debug.layout;
    let shortIdx = 0, longIdx = 0;
    cues.forEach((c, i) => {
      if ((c?.cue.text.length || 0) < (cues[shortIdx]?.cue.text.length || 0)) shortIdx = i;
      if ((c?.cue.text.length || 0) > (cues[longIdx]?.cue.text.length || 0)) longIdx = i;
    });
    const snaps = [];
    const snap = (phase) => {
      const subLine = subBox.querySelector('.xp-sub-line');
      return {
        phase,
        anchorY: anchor.getBoundingClientRect().top + window.scrollY,
        capH: cap.getBoundingClientRect().height,
        subH: sub.getBoundingClientRect().height,
        subBoxH: subBox.getBoundingClientRect().height,
        overflowX: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
        subLineOverflow: subLine ? Math.max(0, subLine.scrollHeight - subLine.clientHeight - 2) : 0,
        capTextOverflow: capText.clientHeight > 0 ? Math.max(0, capText.scrollHeight - capText.clientHeight - 2) : 0,
        subText: subLine ? subLine.textContent.trim() : '',
        capPage: capText.textContent.trim(),
      };
    };
    api.pause();
    if (xp.dataset.cc !== 'on') xp.querySelector('.xp-btn-cc').click();
    api.debug.seek(layout[shortIdx].t0 + 20);
    await raf2();
    snaps.push(snap('cc-on-short'));
    api.debug.seek(layout[longIdx].t0 + 20);
    await raf2();
    snaps.push(snap('cc-on-long-start'));
    api.debug.seek(layout[longIdx].t0 + Math.max(20, layout[longIdx].narr - 200));
    await raf2();
    snaps.push(snap('cc-on-long-end'));

    xp.querySelector('.xp-size').click();
    await raf2();
    snaps.push(snap('cc-size-next-1'));
    xp.querySelector('.xp-size').click();
    await raf2();
    snaps.push(snap('cc-size-next-2'));
    xp.querySelector('.xp-size').click();
    await raf2();

    xp.querySelector('.xp-btn-cc').click();
    api.debug.seek(layout[shortIdx].t0 + 20);
    await raf2();
    snaps.push(snap('cc-off-short'));
    api.debug.seek(layout[longIdx].t0 + 20);
    await raf2();
    snaps.push(snap('cc-off-long-start'));
    api.debug.seek(layout[longIdx].t0 + Math.max(20, layout[longIdx].narr - 200));
    await raf2();
    snaps.push(snap('cc-off-long-end'));

    xp.querySelector('.xp-btn-cc').click();
    await raf2();
    snaps.push(snap('cc-back-on'));

    const transcriptText = document.querySelector('.xp-transcript').textContent;
    const longFull = cues[longIdx].cue.text;
    return { snaps, longFull, transcriptHasLong: transcriptText.includes(longFull.slice(0, 40)) };
  })()`);

  for (const s of stepSummary.snaps) {
    checkLayout(s.phase, s);
    if (s.subLineOverflow > 0) findings.push(`subtitle wrapped past 2 lines at ${s.phase}: +${s.subLineOverflow}px`);
    if (s.capTextOverflow > 0) findings.push(`caption panel wrapped past 2 lines at ${s.phase}: +${s.capTextOverflow}px`);
  }
  const ccOnShort = stepSummary.snaps.find((s) => s.phase === 'cc-on-short');
  const ccOnLongStart = stepSummary.snaps.find((s) => s.phase === 'cc-on-long-start');
  const ccOnLongEnd = stepSummary.snaps.find((s) => s.phase === 'cc-on-long-end');
  const ccOffLongStart = stepSummary.snaps.find((s) => s.phase === 'cc-off-long-start');
  const ccOffLongEnd = stepSummary.snaps.find((s) => s.phase === 'cc-off-long-end');
  if (Math.abs(ccOnShort.subBoxH - ccOnLongStart.subBoxH) > 0.5) {
    findings.push(`subtitle box height changed short->long: ${ccOnShort.subBoxH} -> ${ccOnLongStart.subBoxH}`);
  }
  if (stepSummary.longFull.length > 160) {
    if (ccOnLongStart.subText === ccOnLongEnd.subText) findings.push('long step subtitles did not paginate across time');
    if (ccOffLongStart.capPage === ccOffLongEnd.capPage) findings.push('long step CC-off caption did not paginate across time');
  }
  if (!stepSummary.transcriptHasLong) findings.push('transcript missing full long-step text');

  // 3. Scrubber tooltip horizontal & vertical bounds (centered scroll + scrolled near top of viewport).
  const measureTip = async (phase, x, y, checkSafeTop = false) => {
    await moveMouse(x, y);
    await sleep(50);
    const snap = await evalStrict(`(() => {
      const tip = document.querySelector('.xp-tip');
      const scrub = document.querySelector('.xp-scrub');
      const header = document.querySelector('.site-header');
      const hr = header ? header.getBoundingClientRect() : null;
      const safeTop = hr && hr.bottom > 0 && hr.top <= 1 && hr.bottom < window.innerHeight / 2 ? hr.bottom : 0;
      const anchor = document.getElementById('transcript');
      const tr = tip.getBoundingClientRect();
      const sr = scrub.getBoundingClientRect();
      return {
        hidden: tip.hidden,
        side: tip.dataset.side || null,
        left: tr.left, right: tr.right, top: tr.top, bottom: tr.bottom,
        scrubLeft: sr.left, scrubRight: sr.right,
        safeTop,
        vw: window.innerWidth, vh: window.innerHeight,
        anchorY: anchor.getBoundingClientRect().top + window.scrollY,
        subH: document.querySelector('.xp-sub').getBoundingClientRect().height,
        capH: document.querySelector('.xp-caption').getBoundingClientRect().height,
        overflowX: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
      };
    })()`);
    checkLayout(phase, snap);
    if (snap.hidden) findings.push(`scrubber tooltip hidden at ${phase}`);
    if (snap.left < -0.5 || snap.right > snap.vw + 0.5) {
      findings.push(`tooltip clipped horizontally at ${phase}: [${snap.left.toFixed(1)}, ${snap.right.toFixed(1)}] in ${snap.vw}`);
    }
    if (snap.top < -0.5 || snap.bottom > snap.vh + 0.5) {
      findings.push(`tooltip clipped vertically at ${phase}: [${snap.top.toFixed(1)}, ${snap.bottom.toFixed(1)}] in ${snap.vh}`);
    }
    if (checkSafeTop && snap.top < snap.safeTop - 0.5) {
      findings.push(`tooltip obscured by sticky header at ${phase}: top=${snap.top.toFixed(1)} < safeTop=${snap.safeTop.toFixed(1)}`);
    }
    if (snap.left < snap.scrubLeft - 0.5 || snap.right > snap.scrubRight + 0.5) {
      findings.push(`tooltip overflowed scrubber at ${phase}: [${snap.left.toFixed(1)}, ${snap.right.toFixed(1)}] vs [${snap.scrubLeft.toFixed(1)}, ${snap.scrubRight.toFixed(1)}]`);
    }
    return snap;
  };

  await evalStrict(`document.querySelector('.xp-scrub').scrollIntoView({ block: 'center', behavior: 'instant' })`);
  await evalStrict('new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))');
  await sleep(80);
  const scrubRect = await evalStrict(`(() => {
    const r = document.querySelector('.xp-scrub').getBoundingClientRect();
    return { left: r.left, top: r.top, width: r.width, height: r.height };
  })()`);
  for (const [name, frac] of [['left', 0.01], ['quarter', 0.25], ['mid', 0.5], ['three-quarters', 0.75], ['right', 0.99]]) {
    await measureTip(`scrub-hover-${name}`, scrubRect.left + scrubRect.width * frac, scrubRect.top + scrubRect.height / 2);
  }

  // Stress-test both ends AND scrolled-near-top vertical flip with a long two-line title.
  await evalStrict(`(() => {
    const steps = document.querySelector('.figure-stage[data-figure]')._xp.steps;
    const longTitle = 'A deliberately long step title that wraps onto two lines and stays inside viewport bounds';
    steps[0]._savedTitle = steps[0].title;
    steps[steps.length - 1]._savedTitle = steps[steps.length - 1].title;
    steps[0].title = longTitle;
    steps[steps.length - 1].title = longTitle;
  })()`);
  await measureTip('scrub-hover-long-left', scrubRect.left + scrubRect.width * 0.005, scrubRect.top + scrubRect.height / 2);
  await measureTip('scrub-hover-long-right', scrubRect.left + scrubRect.width * 0.995, scrubRect.top + scrubRect.height / 2);

  // Scroll scrubber close to top of window (just under the sticky header) so above placement would clip.
  await evalStrict(`(() => {
    const scrub = document.querySelector('.xp-scrub');
    const header = document.querySelector('.site-header');
    const hBottom = header ? header.getBoundingClientRect().bottom : 0;
    const targetTop = Math.max(15, hBottom + 10);
    window.scrollBy({ top: scrub.getBoundingClientRect().top - targetTop, behavior: 'instant' });
  })()`);
  await evalStrict('new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))');
  await sleep(80);
  const topScrubRect = await evalStrict(`(() => {
    const r = document.querySelector('.xp-scrub').getBoundingClientRect();
    return { left: r.left, top: r.top, width: r.width, height: r.height };
  })()`);
  const topTip = await measureTip(
    'scrub-hover-near-top',
    topScrubRect.left + topScrubRect.width * 0.01,
    topScrubRect.top + topScrubRect.height / 2,
    true,
  );
  if (topTip.side !== 'below') {
    findings.push(`expected tooltip to flip below track near viewport top, got side=${topTip.side}`);
  }
  await evalStrict(`(() => {
    const steps = document.querySelector('.figure-stage[data-figure]')._xp.steps;
    steps[0].title = steps[0]._savedTitle;
    steps[steps.length - 1].title = steps[steps.length - 1]._savedTitle;
  })()`);
  await moveMouse(2, 2);
  await sleep(30);

  // 5. Real trusted-click fullscreen enter & exit with captions and controls visible.
  await evalStrict(`document.querySelector('.xp-btn-full')?.scrollIntoView({ block: 'center', behavior: 'instant' })`);
  await evalStrict('new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))');
  await sleep(80);
  const fsBtn = await evalStrict(`(() => {
    const xp = document.querySelector('.xp');
    const bFull = xp.querySelector('.xp-btn-full');
    const supported = Boolean(document.fullscreenEnabled || document.webkitFullscreenEnabled);
    const r = bFull ? bFull.getBoundingClientRect() : null;
    return {
      exists: !!bFull,
      hidden: bFull ? bFull.hidden : null,
      supported,
      cx: r ? r.left + r.width / 2 : 0,
      cy: r ? r.top + r.height / 2 : 0,
    };
  })()`);
  if (!fsBtn.exists) {
    findings.push('fullscreen button missing');
  } else if (fsBtn.hidden === fsBtn.supported) {
    findings.push(`fullscreen button visibility mismatch: supported=${fsBtn.supported}, hidden=${fsBtn.hidden}`);
  } else if (fsBtn.supported) {
    await clickAt(fsBtn.cx, fsBtn.cy);
    const entered = await evalStrict(`new Promise((done) => {
      const xp = document.querySelector('.xp');
      const deadline = Date.now() + 1500;
      const poll = () => {
        if (document.fullscreenElement === xp || Date.now() > deadline) done(document.fullscreenElement === xp);
        else setTimeout(poll, 30);
      };
      poll();
    })`);
    if (!entered) {
      findings.push('trusted click on .xp-btn-full did not enter fullscreen');
    } else {
      await sleep(80);
      const fsInside = await evalStrict(`(async () => {
        const raf2 = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const xp = document.querySelector('.xp');
        const checkVis = (el) => {
          const r = el.getBoundingClientRect();
          const cs = getComputedStyle(el);
          return {
            vis: cs.visibility !== 'hidden' && cs.display !== 'none' && r.width > 0 && r.height > 0,
            inView: r.top >= -1 && r.bottom <= window.innerHeight + 1 && r.left >= -1 && r.right <= window.innerWidth + 1,
          };
        };
        const bFull = xp.querySelector('.xp-btn-full');
        const ccOnState = {
          pressed: bFull.getAttribute('aria-pressed'),
          screen: checkVis(xp.querySelector('.xp-screen')),
          subBox: checkVis(xp.querySelector('.xp-sub-box')),
          scrub: checkVis(xp.querySelector('.xp-scrub')),
          controls: checkVis(xp.querySelector('.xp-controls')),
        };
        xp.querySelector('.xp-btn-cc').click();
        await raf2();
        const ccOffCap = checkVis(xp.querySelector('.xp-caption'));
        xp.querySelector('.xp-btn-cc').click();
        await raf2();
        const r = bFull.getBoundingClientRect();
        return { ccOnState, ccOffCap, exitX: r.left + r.width / 2, exitY: r.top + r.height / 2 };
      })()`);
      if (fsInside.ccOnState.pressed !== 'true') findings.push('fullscreen aria-pressed not true');
      for (const part of ['screen', 'subBox', 'scrub', 'controls']) {
        if (!fsInside.ccOnState[part].vis || !fsInside.ccOnState[part].inView) {
          findings.push(`fullscreen ${part} not visible in viewport: ${JSON.stringify(fsInside.ccOnState[part])}`);
        }
      }
      if (!fsInside.ccOffCap.vis || !fsInside.ccOffCap.inView) {
        findings.push(`fullscreen CC-off caption panel not visible: ${JSON.stringify(fsInside.ccOffCap)}`);
      }
      await clickAt(fsInside.exitX, fsInside.exitY);
      const exited = await evalStrict(`new Promise((done) => {
        const deadline = Date.now() + 1500;
        const poll = () => {
          if (document.fullscreenElement === null || Date.now() > deadline) done(document.fullscreenElement === null);
          else setTimeout(poll, 30);
        };
        poll();
      })`);
      if (!exited) findings.push('trusted click on .xp-btn-full did not exit fullscreen');
      await sleep(80);
    }
  }

  return { label, findings };
}

async function checkFullscreenUnsupported(browser, base, pageName) {
  const tab = await browser.openTab();
  const findings = [];
  try {
    await tab.page('Page.addScriptToEvaluateOnNewDocument', {
      source: [
        'Object.defineProperty(Document.prototype, "fullscreenEnabled", { get: () => false, configurable: true });',
        'Object.defineProperty(Document.prototype, "webkitFullscreenEnabled", { get: () => false, configurable: true });',
      ].join('\n'),
    });
    await tab.navigate(base + pageName, { pollMs: 50 });
    await tab.evaluate(WAIT_READY, { throwOnException: true });
    const hidden = await tab.evaluate('document.querySelector(".xp-btn-full")?.hidden ?? null', { throwOnException: true });
    if (hidden !== true) findings.push(`expected fullscreen button hidden when fullscreenEnabled=false, got ${hidden}`);
  } finally {
    await tab.close();
  }
  return { label: `${pageName} [fullscreenEnabled=false]`, findings };
}

const server = await startStaticServer(root);
const browser = await launchBrowser({ prefix: 'docs-player-check-' });
let failures = 0;
let passed = 0;
try {
  for (const pageName of pages) {
    for (const view of VIEWS) {
      const tab = await browser.openTab();
      try {
        await tab.page('Emulation.setDeviceMetricsOverride', {
          width: view.width, height: view.height, deviceScaleFactor: 1, mobile: view.mobile,
        });
        await tab.page('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: view.theme }] });
        await tab.navigate(server.base + pageName, { pollMs: 50 });
        await tab.evaluate(WAIT_READY, { throwOnException: true });
        await tab.evaluate(`document.documentElement.dataset.theme = ${JSON.stringify(view.theme)}`, { throwOnException: true });
        for (const track of TRACKS) {
          const { label, findings } = await checkTrack(tab, pageName, view, track);
          if (findings.length) {
            failures += 1;
            console.error(`FAIL ${label}: ${findings.join('; ')}`);
          } else {
            passed += 1;
            console.log(`ok   ${label}`);
          }
        }
      } finally {
        await tab.close();
      }
    }
    const unsup = await checkFullscreenUnsupported(browser, server.base, pageName);
    if (unsup.findings.length) {
      failures += 1;
      console.error(`FAIL ${unsup.label}: ${unsup.findings.join('; ')}`);
    } else {
      passed += 1;
      console.log(`ok   ${unsup.label}`);
    }
  }
} finally {
  await browser.close();
  server.close();
}
console.log(`${passed} of ${passed + failures} player checks passed`);
process.exit(failures ? 1 : 0);
