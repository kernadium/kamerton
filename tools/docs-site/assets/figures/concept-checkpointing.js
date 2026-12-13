// Interactive explainer: activation checkpointing (a technique no Kamerton engine uses).
// Compares full retention (cached routes) against per-block and sqrt(L) segment recomputation.
const STRATEGIES = [
  { id: 'full', label: 'Cached routes today (store all)' },
  { id: 'block', label: 'Future: checkpoint every block' },
  { id: 'sqrt', label: 'Future: √L segments' },
];

export default function mount(stage, ctx = {}) {
  const uid = 'cc' + Math.random().toString(36).slice(2, 7);
  const reduced = Boolean(ctx.reducedMotion) || matchMedia('(prefers-reduced-motion: reduce)').matches;
  let strategy = 'block';
  let blocks = 16;
  let phaseStep = 0; // 0 = forward done, 1..blocks = backward processing block (blocks - phaseStep)
  let playing = false;
  let timer = 0;
  let level = ctx.level || 'simple';

  stage.classList.add('sf', 'cf');
  stage.innerHTML = `
    <div class="sf-head">
      <p class="sf-title">Recomputation timeline: trade one extra forward pass for memory</p>
      <span class="sf-tag cf-tag-future">Reference technique — not used by Kamerton</span>
    </div>
    <div class="sf-toolbar">
      <div class="sf-group"><span class="sf-label" id="${uid}-sl">Strategy</span>
        <div class="sf-seg" role="group" aria-labelledby="${uid}-sl">
          ${STRATEGIES.map((item) => `<button type="button" data-strategy="${item.id}">${item.label}</button>`).join('')}
        </div>
      </div>
      <div class="sf-group"><span class="sf-label" id="${uid}-bl">Blocks (L)</span>
        <div class="sf-seg" role="group" aria-labelledby="${uid}-bl">
          ${[4, 8, 16].map((count) => `<button type="button" data-blocks="${count}">${count}</button>`).join('')}
        </div>
      </div>
    </div>
    <div class="cf-controls">
      <button type="button" class="sf-btn" data-act="prev" aria-label="Previous backward step"><svg viewBox="0 0 24 24"><path d="M15 18l-6-6 6-6"/></svg></button>
      <button type="button" class="sf-btn" data-act="play" aria-label="Play or pause timeline"><svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg></button>
      <button type="button" class="sf-btn" data-act="next" aria-label="Next backward step"><svg viewBox="0 0 24 24"><path d="M9 18l6-6-6-6"/></svg></button>
      <span class="sf-note cf-step-text"></span>
    </div>
    <div class="cf-plot"></div>
    <ul class="sf-legend" aria-hidden="true">
      <li><i style="--k:var(--sf-2)"></i>Full block cache stored</li>
      <li><i style="--k:var(--sf-5)"></i>Boundary checkpoint only</li>
      <li><i style="--k:var(--sf-6)"></i>Recomputed forward now</li>
      <li><i style="--k:var(--sf-4)"></i>Backward done (freed)</li>
    </ul>
    <dl class="sf-stats cf-stats"></dl>
    <div class="sf-panel cf-detail" aria-live="polite"></div>`;

  const query = (selector) => stage.querySelector(selector);
  const plot = query('.cf-plot');
  const stats = query('.cf-stats');
  const detail = query('.cf-detail');
  const stepText = query('.cf-step-text');
  const playBtn = query('[data-act="play"]');

  const segmentSize = () => {
    if (strategy === 'full') return 0;
    if (strategy === 'block') return 1;
    return Math.max(2, Math.round(Math.sqrt(blocks)));
  };

  function blockState(index) {
    // Blocks are 0..blocks-1; backward sweeps from blocks-1 down to 0 as phaseStep goes 1..blocks.
    if (phaseStep === 0) {
      if (strategy === 'full') return 'full';
      const seg = segmentSize();
      return index % seg === 0 ? 'ckpt' : 'empty';
    }
    const activeIdx = blocks - phaseStep;
    if (index > activeIdx) return 'done';
    if (strategy === 'full') return index === activeIdx ? 'active' : 'full';
    const seg = segmentSize();
    const activeSegStart = Math.floor(activeIdx / seg) * seg;
    if (index >= activeSegStart && index <= activeIdx) return 'recomp';
    return index % seg === 0 ? 'ckpt' : 'empty';
  }

  function stopPlay() {
    playing = false;
    clearInterval(timer);
    playBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
  }

  function draw() {
    stage.querySelectorAll('[data-strategy]').forEach((btn) => btn.setAttribute('aria-pressed', String(btn.dataset.strategy === strategy)));
    stage.querySelectorAll('[data-blocks]').forEach((btn) => btn.setAttribute('aria-pressed', String(Number(btn.dataset.blocks) === blocks)));

    const width = Math.max(300, Math.round(plot.clientWidth || 700));
    const padX = 12;
    const gap = 4;
    const boxW = Math.max(12, (width - 2 * padX - gap * (blocks - 1)) / blocks);
    const height = 108;

    const palette = {
      full: 'var(--sf-2)',
      active: 'var(--sf-2)',
      ckpt: 'var(--sf-5)',
      recomp: 'var(--sf-6)',
      done: 'var(--sf-4)',
      empty: 'var(--sf-hair)',
    };
    const cells = [];
    for (let idx = 0; idx < blocks; idx += 1) {
      const state = blockState(idx);
      const xPos = padX + idx * (boxW + gap);
      const isCkpt = state === 'ckpt';
      const fill = state === 'empty'
        ? 'transparent'
        : `color-mix(in oklch, ${palette[state]} ${state === 'done' ? 16 : 26}%, transparent)`;
      const stroke = palette[state];
      cells.push(`
        <rect x="${xPos.toFixed(1)}" y="24" width="${boxW.toFixed(1)}" height="54" rx="6"
              fill="${fill}" stroke="${stroke}" stroke-width="${state === 'recomp' || state === 'active' ? 2.2 : 1.2}"
              ${state === 'empty' ? 'stroke-dasharray="3 3"' : ''}/>
        ${isCkpt ? `<rect x="${xPos.toFixed(1)}" y="24" width="5" height="54" rx="2" fill="var(--sf-5)"/>` : ''}
        <text class="sf-mono sf-text-muted" x="${(xPos + boxW / 2).toFixed(1)}" y="94" text-anchor="middle">${idx + 1}</text>`);
    }

    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="Timeline across ${blocks} residual blocks for ${strategy} strategy at step ${phaseStep}.">
      <text class="sf-text-muted" x="${padX}" y="14">Block 1 (input side) → Block ${blocks} (output side)</text>
      ${cells.join('')}
    </svg>`;

    // Compute exact memory & forward-pass figures using Network 2 widths (D=768, F=2048).
    const dimD = 768;
    const dimF = 2048;
    const fullBlock = 3 * dimD + 3 * dimF;
    const standardMem = blocks * fullBlock;
    const seg = segmentSize();
    const ckptCount = strategy === 'full' ? 0 : Math.ceil(blocks / seg);
    const peakMem = strategy === 'full'
      ? standardMem
      : ckptCount * dimD + seg * fullBlock;
    const savedPct = Math.max(0, (1 - peakMem / standardMem) * 100);
    const fwdPasses = strategy === 'full' ? 1.0 : 2.0;

    stepText.textContent = phaseStep === 0
      ? 'Forward pass complete (ready for backward)'
      : `Backward pass at block ${blocks - phaseStep + 1} of ${blocks}`;

    stats.innerHTML = `
      <div class="sf-stat"><dt>Peak activation memory</dt><dd>${(peakMem / standardMem * 100).toFixed(0)}% of full</dd><span class="n">${savedPct > 0 ? `Saves ${savedPct.toFixed(0)}% vs storing every block` : 'Stores every block (cached routes)'}</span></div>
      <div class="sf-stat"><dt>Forward work per step</dt><dd>${fwdPasses.toFixed(1)}× forward</dd><span class="n">${strategy === 'full' ? 'No recomputation' : '~1 extra forward pass during backward'}</span></div>
      <div class="sf-stat"><dt>Saved checkpoints</dt><dd>${strategy === 'full' ? `All ${blocks} full caches` : `${ckptCount} boundary inputs`}</dd><span class="n">${strategy === 'full' ? 'Every intermediate kept' : `${seg} active block(s) live at once`}</span></div>`;

    detail.innerHTML = strategy === 'full'
      ? (level === 'expert'
        ? `<strong>Current cached-backward routes:</strong> all ${blocks} blocks retain their full activation records (O(L(D + F)) activation memory) with 1.0× forward compute. Python JAX's jax.grad route instead reruns the full forward graph without segmented checkpointing.`
        : `<strong>What cached routes do today:</strong> every block keeps its full scratchpad until the backward pass reaches it. Memory grows with block count. (Python JAX's jax.grad route reruns the full forward pass instead of saving block bookmarks.)`)
      : `<strong>With activation checkpointing:</strong> only ${ckptCount} block-boundary input${ckptCount === 1 ? '' : 's'} stay in memory. As backward sweeps from block ${blocks} to block 1, each ${seg}-block segment reruns forward from its saved checkpoint, computes gradients, and frees its scratchpad.`;
  }

  stage.querySelectorAll('[data-strategy]').forEach((btn) => btn.addEventListener('click', () => {
    strategy = btn.dataset.strategy;
    phaseStep = 0;
    stopPlay();
    draw();
  }));
  stage.querySelectorAll('[data-blocks]').forEach((btn) => btn.addEventListener('click', () => {
    blocks = Number(btn.dataset.blocks);
    phaseStep = 0;
    stopPlay();
    draw();
  }));
  query('[data-act="prev"]').addEventListener('click', () => { stopPlay(); phaseStep = Math.max(0, phaseStep - 1); draw(); });
  query('[data-act="next"]').addEventListener('click', () => { stopPlay(); phaseStep = (phaseStep + 1) % (blocks + 1); draw(); });
  playBtn.addEventListener('click', () => {
    if (playing) { stopPlay(); return; }
    playing = true;
    playBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M7 5h4v14H7zm6 0h4v14h-4z"/></svg>';
    timer = setInterval(() => {
      phaseStep = (phaseStep + 1) % (blocks + 1);
      draw();
      if (phaseStep === blocks) stopPlay();
    }, reduced ? 900 : 550);
  });
  ctx.onLevelChange?.((next) => { level = next; draw(); });
  let lastW = 0;
  new ResizeObserver(([entry]) => {
    const nextW = Math.round(entry.contentRect.width);
    if (lastW && Math.abs(nextW - lastW) > 8) requestAnimationFrame(draw);
    lastW = nextW;
  }).observe(plot);
  draw();
}
