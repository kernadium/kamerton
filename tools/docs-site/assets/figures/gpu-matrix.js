// Matrix cores versus SIMD on one 16x16x16 tile: C = A x B (+ C).
// Count model (illustrative, no timing): a 32-lane wave issuing one multiply-add
// per lane per vector instruction needs 16*16*16 / 32 = 128 instructions; one
// v_wmma_f32_16x16x16_bf16 instruction covers the same 4096 multiply-adds.
const NS = 'http://www.w3.org/2000/svg';
const N = 16;
const LANES = 32;
const SIMD_STEPS = (N * N * N) / LANES; // 128

function panel(host, id, title, sub) {
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 340 356');
  svg.setAttribute('class', 'gm-svg');
  svg.setAttribute('role', 'img');
  const CELL = 14, GAP = 2, X = 58, Y = 66;
  let s = `<text x="16" y="20" class="gm-t gm-strong">${title}</text>
    <text x="16" y="38" class="gm-t gm-muted">${sub}</text>
    <text x="${X - 13}" y="${Y - 16}" text-anchor="middle" class="gm-t gm-small">A</text>
    <text x="${X + 127}" y="${Y - 16}" text-anchor="middle" class="gm-t gm-small">B</text>`;
  for (let i = 0; i < N; i += 1) {
    s += `<rect class="gm-a" data-a="${i}" x="${X - 18}" y="${Y + i * (CELL + GAP)}" width="10" height="${CELL}" rx="3"/>`;
    s += `<rect class="gm-b" data-b="${i}" x="${X + i * (CELL + GAP)}" y="${Y - 8 - 0}" width="${CELL}" height="5" rx="2.5" transform="translate(0,-2)"/>`;
  }
  for (let r = 0; r < N; r += 1) {
    for (let c = 0; c < N; c += 1) {
      s += `<rect class="gm-c" data-r="${r}" data-c="${c}" x="${X + c * (CELL + GAP)}" y="${Y + r * (CELL + GAP)}" width="${CELL}" height="${CELL}" rx="3.5"/>`;
    }
  }
  s += `<rect class="gm-sweep" x="${X - 4}" y="${Y - 4}" width="262" height="262" rx="10"/>`;
  s += `<text x="${X + 127}" y="${Y + 280}" text-anchor="middle" class="gm-t gm-num gm-strong" data-k="count"></text>`;
  svg.innerHTML = s;
  host.appendChild(svg);
  return {
    svg,
    cells: [...svg.querySelectorAll('.gm-c')],
    a: [...svg.querySelectorAll('.gm-a')],
    b: [...svg.querySelectorAll('.gm-b')],
    count: svg.querySelector('[data-k=count]'),
    sweep: svg.querySelector('.gm-sweep'),
  };
}

export default function mount(stage, ctx = {}) {
  const reduced = Boolean(ctx.reducedMotion) ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  stage.classList.add('gm');
  stage.innerHTML = `
    <div class="gm-head">
      <p class="gm-title">The same 4,096 multiply-adds, two kinds of instruction</p>
      <p class="gm-sub">A 16 × 16 output tile C = A × B with a reduction length of 16. Each square is one output.</p>
    </div>
    <div class="gm-controls" role="group" aria-label="Animation controls">
      <button type="button" data-act="prev" aria-label="Previous instruction"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 6l-6 6 6 6"/></svg></button>
      <button type="button" data-act="play" aria-pressed="false" aria-label="Play"><svg viewBox="0 0 24 24" aria-hidden="true"><path class="gm-pi" d="M8 5v14l11-7z"/></svg></button>
      <button type="button" data-act="next" aria-label="Next instruction"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg></button>
      <button type="button" data-act="reset">Reset</button>
      <span class="gm-hint">Arrow keys step when a button has focus</span>
    </div>
    <div class="gm-panels"></div>
    <ul class="gm-legend" aria-hidden="true">
      <li><span class="gm-sw gm-sw-a"></span>A: activations (BF16)</li>
      <li><span class="gm-sw gm-sw-b"></span>B: weights (BF16)</li>
      <li><span class="gm-sw gm-sw-c"></span>C: outputs, summed in FP32</li>
      <li><span class="gm-sw gm-sw-on"></span>being updated by this instruction</li>
    </ul>
    <p class="gm-note" data-level="expert">Vector path: lane <i>l</i> of instruction <i>s</i> owns output (2⌊s/16⌋ + ⌊l/16⌋, l mod 16) and adds A[i,k]·B[k,j] for k = s mod 16. Matrix path: one wave executes D = A·B + C for the whole tile. Counts ignore loads and conversions and say nothing about time.</p>
    <p class="gm-sr" aria-live="polite"></p>`;
  const host = stage.querySelector('.gm-panels');
  const simd = panel(host, 'simd', 'Vector (SIMD) instructions', '32 lanes, one multiply-add per lane');
  const mat = panel(host, 'mat', 'One matrix instruction', 'v_wmma_f32_16x16x16_bf16, whole tile');
  simd.svg.setAttribute('aria-label', 'Vector path: 128 instructions, each updating 32 outputs by one multiply-add.');
  mat.svg.setAttribute('aria-label', 'Matrix path: one instruction updates all 256 outputs with 16 multiply-adds each.');
  const live = stage.querySelector('.gm-sr');
  const playBtn = stage.querySelector('[data-act=play]');
  const playIcon = stage.querySelector('.gm-pi');
  let step = 0; // instructions issued on the vector path (0..128)
  let timer = 0;

  function draw() {
    // vector path: groups of 2 rows, k advances within a group
    const done = step; // instructions issued
    const group = Math.floor((done - 1) / N);
    const k = (done - 1) % N;
    simd.cells.forEach((cell) => {
      const r = Number(cell.dataset.r);
      const g = Math.floor(r / 2);
      let progress = 0;
      if (g < Math.floor(done / N)) progress = 1;
      else if (done > 0 && g === group) progress = (k + 1) / N;
      cell.style.setProperty('--p', progress.toFixed(3));
      cell.classList.toggle('is-on', done > 0 && g === group && done <= SIMD_STEPS);
      cell.classList.toggle('is-done', progress === 1);
    });
    simd.a.forEach((a, i) => a.classList.toggle('is-on', done > 0 && Math.floor(i / 2) === group));
    simd.b.forEach((b) => b.classList.toggle('is-on', done > 0 && done <= SIMD_STEPS));
    simd.count.textContent = `${done} / ${SIMD_STEPS} instructions · ${done * LANES} multiply-adds`;
    // matrix path: one instruction covers everything
    const mdone = step >= 1 ? 1 : 0;
    mat.cells.forEach((cell) => {
      cell.style.setProperty('--p', String(mdone));
      cell.classList.toggle('is-on', step === 1);
      cell.classList.toggle('is-done', mdone === 1);
    });
    mat.a.forEach((a) => a.classList.toggle('is-on', step === 1));
    mat.b.forEach((b) => b.classList.toggle('is-on', step === 1));
    mat.count.textContent = `${mdone} / 1 instruction · ${mdone * N * N * N} multiply-adds`;
    if (step === 1 && !reduced) {
      mat.sweep.classList.remove('go'); void mat.sweep.getBoundingClientRect(); mat.sweep.classList.add('go');
    }
    live.textContent = `Vector path: ${done} of ${SIMD_STEPS} instructions. Matrix path: ${mdone} of 1.`;
  }

  function stop() {
    clearInterval(timer); timer = 0;
    playBtn.setAttribute('aria-pressed', 'false');
    playBtn.setAttribute('aria-label', 'Play');
    playIcon.setAttribute('d', 'M8 5v14l11-7z');
  }
  function go(to) { step = Math.max(0, Math.min(SIMD_STEPS, to)); draw(); }
  function play() {
    if (timer) { stop(); return; }
    if (reduced) { go(SIMD_STEPS); return; }
    if (step >= SIMD_STEPS) step = 0;
    playBtn.setAttribute('aria-pressed', 'true');
    playBtn.setAttribute('aria-label', 'Pause');
    playIcon.setAttribute('d', 'M7 5h4v14H7zM13 5h4v14h-4z');
    timer = setInterval(() => { if (step >= SIMD_STEPS) { stop(); return; } go(step + 1); }, 45);
  }
  stage.querySelector('[data-act=prev]').addEventListener('click', () => { stop(); go(step - 1); });
  stage.querySelector('[data-act=next]').addEventListener('click', () => { stop(); go(step + 1); });
  stage.querySelector('[data-act=reset]').addEventListener('click', () => { stop(); go(0); });
  playBtn.addEventListener('click', play);
  stage.querySelector('.gm-controls').addEventListener('keydown', (ev) => {
    if (ev.key === 'ArrowRight') { stop(); go(step + 1); ev.preventDefault(); }
    if (ev.key === 'ArrowLeft') { stop(); go(step - 1); ev.preventDefault(); }
  });
  go(reduced ? SIMD_STEPS : 0);
  if (!reduced && 'IntersectionObserver' in window) {
    // play once when the figure first scrolls into view
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); if (step === 0 && !timer) play(); }
    }, { threshold: 0.5 });
    io.observe(stage);
  }
  return stop;
}
