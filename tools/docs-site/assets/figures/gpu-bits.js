// BF16 / FP32 bit explorer. Exact IEEE-754 bit arithmetic in the browser:
// typed number -> FP32 (round to nearest even, as Math.fround does) -> BF16
// (round to nearest even on the 16 dropped bits, the store rule of our BF16 route).
const NS = 'http://www.w3.org/2000/svg';
const buf = new ArrayBuffer(4);
const f32 = new Float32Array(buf);
const u32 = new Uint32Array(buf);
const toBits = (x) => { f32[0] = x; return u32[0]; };
const fromBits = (b) => { u32[0] = b >>> 0; return f32[0]; };
const hex = (n, w) => n.toString(16).toUpperCase().padStart(w, '0');

function roundBf16(bits) {
  const exp = (bits >>> 23) & 0xff;
  if (exp === 0xff) return { b16: (bits >>> 16) | ((bits & 0x7fffff) ? 0x40 : 0), rule: 'special', low: bits & 0xffff, lsb: 0 };
  const low = bits & 0xffff;
  const lsb = (bits >>> 16) & 1;
  let rule = 'exact';
  if (low !== 0) rule = low < 0x8000 ? 'down' : low > 0x8000 ? 'up' : lsb ? 'tie-up' : 'tie-even';
  return { b16: ((bits + 0x7fff + lsb) >>> 16) & 0xffff, rule, low, lsb };
}

function fmt(x) {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? 'NaN' : (x > 0 ? '+∞' : '−∞');
  if (x === 0) return Object.is(x, -0) ? '−0' : '0';
  const a = Math.abs(x);
  const s = (a >= 1e6 || a < 1e-4) ? x.toExponential(6) : String(Number(x.toPrecision(10)));
  return s.replace('-', '−');
}

// The rounding decision is made on the magnitude bits, so 'down'/'tie-even' move the value toward
// zero and 'up'/'tie-up' away from zero. Whether that is numerically down or up depends on the sign:
// for -0.1 the result -0.10009765625 is away from zero, which is numerically smaller.
function describe(rule, neg) {
  if (rule === 'exact') return ['Fits exactly', 'The dropped 16 bits are all zero, so the BF16 store changes nothing.'];
  if (rule === 'special') return ['Infinity or NaN', 'An all-ones exponent is kept as is; NaN stays NaN.'];
  const toward = rule === 'down' || rule === 'tie-even';
  const dir = toward === !neg ? 'down' : 'up';
  const side = toward ? 'toward zero' : 'away from zero';
  if (rule === 'down' || rule === 'up') {
    return [`Round ${dir} (${side})`,
      `The dropped bits are ${toward ? 'less' : 'more'} than half a step, so the nearer neighbour is the one ${toward ? 'closer to' : 'farther from'} zero: numerically the ${dir === 'down' ? 'smaller' : 'larger'} one.`];
  }
  if (rule === 'tie-even') {
    return [`Tie, stays even (${side})`,
      `Exactly half a step. Ties go to the neighbour whose last kept bit is 0, so the kept bits stay: the value moves ${side}, numerically ${dir}.`];
  }
  return [`Tie, goes ${dir} to even (${side})`,
    `Exactly half a step and the last kept bit is 1, so it goes to the even neighbour, ${side}: numerically ${dir}.`];
}

const PRESETS = [
  ['0.1', '0.1'], ['1/3', String(1 / 3)], ['257', '257'], ['259', '259'],
  ['0.632453', '0.632453'], ['1e-40', '1e-40'], ['3.4e38', '3.4e38'], ['−0.1', '-0.1'],
];

export default function mount(stage, ctx = {}) {
  const reduced = Boolean(ctx.reducedMotion) ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const uid = 'gb' + Math.random().toString(36).slice(2, 8);
  stage.classList.add('gb');
  stage.innerHTML = `
    <div class="gb-head">
      <p class="gb-title">From a number to FP32 bits to BF16 bits</p>
      <p class="gb-sub">BF16 is the top half of FP32. A store keeps 16 bits and rounds away the other 16.</p>
    </div>
    <div class="gb-controls">
      <label for="${uid}-in">Type a number</label>
      <input id="${uid}-in" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" value="0.1" aria-describedby="${uid}-live">
      <div class="gb-presets" role="group" aria-label="Example numbers">
        ${PRESETS.map(([l, v]) => `<button type="button" data-v="${v}">${l}</button>`).join('')}
      </div>
    </div>
    <div class="gb-bits">
      <div class="gb-lab">FP32 <span class="gb-chip" data-k="fp32hex"></span></div>
      <div class="gb-cells gb-fp32"></div>
      <div class="gb-keep"><span>kept by BF16: sign, 8 exponent bits, top 7 fraction bits</span><span>dropped: 16 bits, rounded</span></div>
      <div class="gb-lab">BF16 <span class="gb-chip" data-k="bf16hex"></span></div>
      <div class="gb-cells gb-bf16"></div>
    </div>
    <ul class="gb-legend" aria-hidden="true">
      <li><span class="gb-sw f-sign"></span>sign</li>
      <li><span class="gb-sw f-exp"></span>exponent (scale)</li>
      <li><span class="gb-sw f-frac"></span>fraction (digits)</li>
      <li><span class="gb-sw f-drop"></span>dropped by the BF16 store</li>
    </ul>
    <div class="gb-line-wrap"></div>
    <dl class="gb-read">
      <div><dt>Stored as FP32</dt><dd data-k="fp32"></dd></div>
      <div><dt>Stored as BF16</dt><dd data-k="bf16"></dd></div>
      <div><dt>Rounding error</dt><dd data-k="err"></dd></div>
      <div><dt>Rule applied</dt><dd data-k="rule"></dd></div>
    </dl>
    <p class="gb-why" data-k="why"></p>
    <p class="gb-formula" data-level="expert" data-k="formula"></p>
    <p class="gb-sr" id="${uid}-live" aria-live="polite"></p>`;

  const input = stage.querySelector('input');
  const out = Object.fromEntries([...stage.querySelectorAll('[data-k]')].map((n) => [n.dataset.k, n]));
  const live = stage.querySelector('.gb-sr');
  const fpWrap = stage.querySelector('.gb-fp32');
  const bfWrap = stage.querySelector('.gb-bf16');
  const field = (i) => (i === 31 ? 'f-sign' : i >= 23 ? 'f-exp' : 'f-frac');
  const fpCells = [];
  const bfCells = [];
  for (let i = 31; i >= 0; i -= 1) {
    const c = document.createElement('span');
    c.className = `gb-cell ${field(i)}${i < 16 ? ' is-drop' : ''}${i === 15 ? ' is-half' : ''}`;
    c.title = i === 31 ? 'sign bit' : i >= 23 ? `exponent bit ${i - 23}` : `fraction bit ${i}`;
    fpWrap.appendChild(c); fpCells.push(c);
  }
  for (let i = 15; i >= 0; i -= 1) {
    const c = document.createElement('span');
    c.className = `gb-cell ${i === 15 ? 'f-sign' : i >= 7 ? 'f-exp' : 'f-frac'}`;
    bfWrap.appendChild(c); bfCells.push(c);
  }

  // number line between the two BF16 neighbours
  const W = 560, H = 166, X0 = 44, X1 = W - 44, Y = 102;
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('class', 'gb-line');
  svg.setAttribute('role', 'img');
  svg.innerHTML = `
    <defs><marker id="${uid}-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M1 1 L9 5 L1 9 z" class="gb-ah"/></marker></defs>
    <text x="${X0}" y="18" class="gb-t gb-strong">Where the FP32 value sits between two BF16 neighbours</text>
    <line x1="${X0}" x2="${X1}" y1="${Y}" y2="${Y}" class="gb-axis"/>
    <line x1="${(X0 + X1) / 2}" x2="${(X0 + X1) / 2}" y1="${Y - 14}" y2="${Y + 14}" class="gb-mid"/>
    <text x="${(X0 + X1) / 2}" y="${Y + 52}" text-anchor="middle" class="gb-t gb-muted">half way</text>
    <line x1="${X0}" x2="${X0}" y1="${Y - 12}" y2="${Y + 12}" class="gb-tick" data-n="lo"/>
    <line x1="${X1}" x2="${X1}" y1="${Y - 12}" y2="${Y + 12}" class="gb-tick" data-n="hi"/>
    <text x="${X0 - 6}" y="${Y + 30}" text-anchor="start" class="gb-t gb-num" data-n="lotxt"></text>
    <text x="${X1 + 6}" y="${Y + 30}" text-anchor="end" class="gb-t gb-num" data-n="hitxt"></text>
    <path class="gb-arc" data-n="arc" marker-end="url(#${uid}-ah)"/>
    <circle r="7" cy="${Y}" class="gb-x" data-n="x"/>
    <text y="${Y - 62}" text-anchor="middle" class="gb-t gb-num gb-strong" data-n="xtxt"></text>`;
  stage.querySelector('.gb-line-wrap').appendChild(svg);
  const n = Object.fromEntries([...svg.querySelectorAll('[data-n]')].map((e) => [e.dataset.n, e]));
  let shownX = (X0 + X1) / 2;
  let raf = 0;

  function moveMarker(to) {
    cancelAnimationFrame(raf);
    const from = shownX;
    const start = performance.now();
    const dur = reduced ? 0 : 260;
    const frame = (now) => {
      const k = dur ? Math.min(1, (now - start) / dur) : 1;
      shownX = from + (to - from) * (1 - (1 - k) ** 3);
      n.x.setAttribute('cx', shownX.toFixed(2));
      n.xtxt.setAttribute('x', Math.min(Math.max(shownX, 90), W - 90).toFixed(2));
      if (k < 1) raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
  }

  let prevFp = -1;
  let prevBf = -1;
  function update() {
    const raw = input.value.trim().replace('−', '-').replace(/\s+/g, '');
    let x = raw.includes('/') ? raw.split('/').map(Number).reduce((a, b) => a / b) : Number(raw);
    if (raw === '' || Number.isNaN(x) && !/^nan$/i.test(raw)) {
      input.setAttribute('aria-invalid', 'true');
      live.textContent = 'Not a number. Try 0.1, 257 or 1e-40.';
      return;
    }
    input.removeAttribute('aria-invalid');
    const bits = toBits(x);
    const fp = fromBits(bits);
    const r = roundBf16(bits);
    const bf = fromBits(r.b16 << 16);
    fpCells.forEach((c, k) => {
      const b = (bits >>> (31 - k)) & 1;
      const old = (prevFp >>> (31 - k)) & 1;
      c.textContent = b;
      c.classList.toggle('on', b === 1);
      if (!reduced && prevFp !== -1 && b !== old) { c.classList.remove('flip'); void c.offsetWidth; c.classList.add('flip'); }
    });
    bfCells.forEach((c, k) => {
      const b = (r.b16 >>> (15 - k)) & 1;
      const old = (prevBf >>> (15 - k)) & 1;
      c.textContent = b;
      c.classList.toggle('on', b === 1);
      c.classList.toggle('changed', ((bits >>> (31 - k)) & 1) !== b);
      if (!reduced && prevBf !== -1 && b !== old) { c.classList.remove('flip'); void c.offsetWidth; c.classList.add('flip'); }
    });
    fpCells[16].classList.toggle('is-tie', r.rule.startsWith('tie'));
    prevFp = bits; prevBf = r.b16;
    out.fp32hex.textContent = `0x${hex(bits, 8)}`;
    out.bf16hex.textContent = `0x${hex(r.b16, 4)}`;
    out.fp32.textContent = fmt(fp);
    out.bf16.textContent = fmt(bf);
    const abs = Math.abs(bf - x);
    out.err.textContent = Number.isFinite(abs)
      ? `${fmt(abs)}${x !== 0 ? ` (${(abs / Math.abs(x) * 100).toPrecision(3)}%)` : ''}`
      : Number.isNaN(x) ? 'not a number' : 'overflow to infinity';
    const neg = (bits >>> 31) === 1;
    const [ruleName, ruleWhy] = describe(r.rule, neg);
    out.rule.textContent = ruleName;
    out.why.textContent = ruleWhy + (r.rule === 'special' ? '' : ` Dropped bits: 0x${hex(r.low, 4)} against half a step, 0x8000.`);
    const e = (bits >>> 23) & 0xff;
    const sign = neg ? '−' : '+';
    out.formula.textContent = e === 0
      ? `Subnormal: value = ${sign} 2^−126 × 0.f (exponent field 0). BF16 keeps 7 fraction bits, so its smallest positive subnormal is 2^−133 ≈ 9.18e−41. The error is still at most half a step, 2^−134, but not small relative to the value: below 2^−134 the store gives zero.`
      : e === 0xff ? 'Exponent field 255: infinity or NaN.'
        : !Number.isFinite(bf)
          ? `value = ${sign} 2^${e - 127} × ${(1 + (bits & 0x7fffff) / 2 ** 23).toPrecision(8)} lies at least half a step above the largest finite BF16, (2 − 2^−7) × 2^127 ≈ 3.39e38, so the store overflows to ${sign}∞; the half-step error bound does not apply.`
          : `value = ${sign} 2^(${e} − 127) × 1.f = ${sign} 2^${e - 127} × ${(1 + (bits & 0x7fffff) / 2 ** 23).toPrecision(8)}; one BF16 step here is 2^${e - 127 - 7}, so the rounding error is at most 2^${e - 127 - 8}.`;

    // Number line between the two BF16 neighbours, in numeric order: the left end is the
    // numerically smaller neighbour (for a negative value, the one farther from zero).
    const mag = bits & 0x7fffffff;
    const loBits = mag & 0x7fff0000;                 // neighbour toward zero
    const loMag = fromBits(loBits);
    const hiRaw = fromBits(loBits + 0x10000);        // neighbour away from zero (may overflow)
    const special = r.rule === 'special';
    svg.classList.toggle('is-off', special);
    if (special) { svg.setAttribute('aria-label', 'Infinity or NaN: no neighbours to round between.'); return; }
    const step = Number.isFinite(hiRaw) ? hiRaw - loMag : loMag - fromBits(loBits - 0x10000);
    const hiMag = Number.isFinite(hiRaw) ? hiRaw : loMag + step;
    const left = neg ? -hiMag : loMag;
    const right = neg ? -loMag : hiMag;
    const leftTxt = neg && !Number.isFinite(hiRaw) ? '−∞ (overflow)' : fmt(left);
    const rightTxt = !neg && !Number.isFinite(hiRaw) ? '∞ (overflow)' : fmt(right);
    const t = (fp - left) / (right - left);
    const px = X0 + t * (X1 - X0);
    n.lotxt.textContent = leftTxt;
    n.hitxt.textContent = rightTxt;
    n.xtxt.textContent = fmt(fp);
    const towardZero = ((r.b16 & 0x7fff) << 16) === loBits;
    const target = r.rule === 'exact' ? px : (towardZero !== neg ? X0 : X1);
    const mid = (px + target) / 2;
    n.arc.setAttribute('d', r.rule === 'exact' ? '' : `M${px.toFixed(1)} ${Y - 10} C ${px.toFixed(1)} ${Y - 46}, ${mid.toFixed(1)} ${Y - 54}, ${target.toFixed(1)} ${Y - 14}`);
    n.lo = n.lo || svg.querySelector('[data-n=lo]');
    svg.querySelector('[data-n=lo]').classList.toggle('is-pick', target === X0 && r.rule !== 'exact');
    svg.querySelector('[data-n=hi]').classList.toggle('is-pick', target === X1 && r.rule !== 'exact');
    svg.setAttribute('aria-label', `The FP32 value ${fmt(fp)} lies ${(t * 100).toFixed(1)}% of the way from ${leftTxt} to ${rightTxt}; it rounds to ${fmt(bf)}.`);
    moveMarker(px);
    live.textContent = `${fmt(x)} is stored as FP32 ${fmt(fp)} and as BF16 ${fmt(bf)}. ${ruleName}.`;
  }

  input.addEventListener('input', update);
  stage.querySelectorAll('[data-v]').forEach((b) => b.addEventListener('click', () => { input.value = b.dataset.v; update(); }));
  update();
  return () => cancelAnimationFrame(raf);
}
