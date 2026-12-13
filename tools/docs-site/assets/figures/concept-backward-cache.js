// Interactive explainer: which forward tensors the backward pass keeps, why each value is kept
// once per example rather than once per weight, and how Kamerton's real block cache compares.
const MODELS = {
  scen: { label: 'SCEN-001 1a (64 / 170)', width: 64, hidden: 170, blocks: 2, outW: 64, params: 73728 },
  net1: { label: 'Network 1 (512 / 1,376)', width: 512, hidden: 1376, blocks: 4, outW: 1, params: 8473600 },
  net2: { label: 'Network 2 (768 / 2,048)', width: 768, hidden: 2048, blocks: 16, outW: 1, params: 75535872 },
};

const STAGES = [
  {
    id: 'rmsnorm',
    name: 'RMSNorm',
    status: 'keep',
    kept: 'residual_stream [B, D] + inv_rms [B]',
    simple: 'Keeps the incoming row and its one-number scale per row so backward can undo the scaling.',
    expert: 'RMSNorm backward needs h_l [B, D], inverse_root_mean_square [B] (binary64 in canonical-reference; the engines\' cached-backward routes store FP32 inverse_root_mean_square and mean_square [B], and Rust Burn\'s cache codec adds shifted, root and wide [B, D] and [B, O] restore tensors), and weight normalization_scale [D].',
    count: (model, batch) => batch * model.width + batch,
  },
  {
    id: 'upgate',
    name: 'Up & Gate',
    status: 'keep',
    kept: 'normalized [B, D] (shared once)',
    simple: 'Both projections read the exact same normalized list, so it is saved once and shared across all weights.',
    expert: 'One tensor normalized [B, D] feeds both W_up [F, D] and W_gate [F, D]: 1 input value is reused by 2F weights.',
    count: (model, batch) => batch * model.width,
  },
  {
    id: 'swiglu',
    name: 'SwiGLU',
    status: 'mixed',
    kept: 'up [B, F] + gate [B, F] (not SiLU)',
    simple: 'Saves the up and gate numbers; the reference and every engine except Rust CubeCL recompute SiLU and sigmoid on the fly.',
    expert: 'GRAPH-001 compound SwiGLU needs up_projection [B, F] and gate_projection [B, F]; canonical reference and every engine except Rust CubeCL omit sigmoid_gate and silu_gate (Rust CubeCL\'s native cache also retains FP32 silu_gate [B, F]).',
    count: (model, batch) => 2 * batch * model.hidden,
  },
  {
    id: 'down',
    name: 'Down proj',
    status: 'keep',
    kept: 'gated_activation [B, F]',
    simple: 'Saves the gated list once per row; every outgoing weight in the down projection multiplies it.',
    expert: 'Down projection backward uses gated_activation [B, F] once for all D×F weights in down_projection.weight.',
    count: (model, batch) => batch * model.hidden,
  },
  {
    id: 'residual',
    name: 'Residual add',
    status: 'skip',
    kept: 'Nothing for derivative (next_residual forwarded)',
    simple: 'Adding two lists sends the gradient straight down both branches unchanged; the reference and most engines (including all Julia routes) drop block_delta, while four native engine caches keep it.',
    expert: 'Residual addition needs no saved value for its derivative. Canonical reference and baseline engine caches — including all three Julia routes (Julia Enzyme + OpenBLAS on CPU, and Julia Reactant on CPU and ROCm), which keep the baseline block tensors plus FP32 mean_square and inverse_root_mean_square (Julia Enzyme + OpenBLAS also keeps aliased record bindings; Julia Reactant routes omit aliases) — omit block_delta while retaining next_residual_stream [B, D]. Four native caches (C++ Kokkos, Rust optimized, Rust CubeCL, and Rust Burn) also retain down_projection / block_delta [B, D].',
    count: () => 0,
  },
  {
    id: 'loss',
    name: 'Loss',
    status: 'keep',
    kept: 'output [B, O] (graph) / probs [B, O] (standalone)',
    simple: 'Full-graph forward saves the final scores and computes probabilities when targets arrive; standalone cross-entropy saves the probabilities.',
    expert: 'Graph ActivationRecord caches head output [B, O] (prediction or logits) because forward takes no targets; standalone softmax_cross_entropy_forward caches softmax_probability [B, O] in native statistics dtype.',
    count: (model, batch) => batch * model.outW,
  },
];

const fmtInt = (val) => Math.round(val).toLocaleString('en-US');

export default function mount(stage, ctx = {}) {
  const uid = 'cb' + Math.random().toString(36).slice(2, 7);
  let modelKey = 'net1';
  let batch = 4;
  let activeStage = 'upgate';
  let level = ctx.level || 'simple';
  stage.classList.add('sf', 'cf');
  stage.innerHTML = `
    <div class="sf-head">
      <p class="sf-title">Shared activations per block: once per value, not once per weight</p>
      <span class="sf-tag">GRAPH-001 &amp; engine cache layouts</span>
    </div>
    <div class="sf-toolbar">
      <div class="sf-group"><span class="sf-label" id="${uid}-ml">Network</span>
        <div class="sf-seg" role="group" aria-labelledby="${uid}-ml">
          ${Object.entries(MODELS).map(([key, item]) => `<button type="button" data-model="${key}">${item.label}</button>`).join('')}
        </div>
      </div>
      <div class="sf-group"><span class="sf-label" id="${uid}-bl">Batch (B)</span>
        <div class="sf-seg" role="group" aria-labelledby="${uid}-bl">
          ${[1, 4, 16, 64].map((size) => `<button type="button" data-batch="${size}">${size}</button>`).join('')}
        </div>
      </div>
    </div>
    <div class="cf-plot"></div>
    <ul class="sf-legend" aria-hidden="true">
      <li><i style="--k:var(--sf-2)"></i>Kept for backward</li>
      <li><i style="--k:var(--sf-5)"></i>Partial (SiLU recomputed)</li>
      <li><i style="--k:var(--sf-4)"></i>Needs nothing for derivative</li>
    </ul>
    <div class="sf-panel cf-detail" aria-live="polite"></div>
    <dl class="sf-stats cf-stats"></dl>`;

  const query = (selector) => stage.querySelector(selector);
  const plot = query('.cf-plot');
  const detail = query('.cf-detail');
  const stats = query('.cf-stats');

  function draw() {
    stage.querySelectorAll('[data-model]').forEach((btn) => btn.setAttribute('aria-pressed', String(btn.dataset.model === modelKey)));
    stage.querySelectorAll('[data-batch]').forEach((btn) => btn.setAttribute('aria-pressed', String(Number(btn.dataset.batch) === batch)));

    const model = MODELS[modelKey];
    const width = Math.max(300, Math.round(plot.clientWidth || 700));
    const compact = width < 540;
    const cols = compact ? 2 : 3;
    const tileW = Math.floor((width - 12 * (cols - 1)) / cols);
    const tileH = 74;
    const stripTop = 98;
    const rowsNeeded = Math.ceil(STAGES.length / cols);
    const height = stripTop + rowsNeeded * (tileH + 10) + 8;

    // Top sharing band: one input value fans out to F weights in one projection
    const fanMid = Math.round(width * 0.5);
    const fanSvg = `
      <rect x="2" y="4" width="${width - 4}" height="82" rx="12" fill="var(--sf-wash)" stroke="var(--sf-hair)"/>
      <text class="sf-text-strong" x="14" y="24">Why once per value: 1 saved input feeds every weight reading it</text>
      <circle cx="42" cy="54" r="11" fill="color-mix(in oklch, var(--sf-2) 22%, transparent)" stroke="var(--sf-2)" stroke-width="1.8"/>
      <text class="sf-mono sf-text-strong" x="42" y="58" text-anchor="middle">x</text>
      ${[-20, -7, 7, 20].map((dy) => `
        <line x1="54" y1="54" x2="${Math.min(180, fanMid - 24)}" y2="${54 + dy}" stroke="var(--sf-2)" stroke-width="1.5" opacity="0.75"/>
        <circle cx="${Math.min(188, fanMid - 16)}" cy="${54 + dy}" r="4.5" fill="var(--sf-1)"/>`).join('')}
      <text class="sf-text-muted" x="${Math.min(204, fanMid)}" y="48">1 activation row (${fmtInt(model.width)} values)</text>
      <text class="sf-mono sf-text" x="${Math.min(204, fanMid)}" y="66">reused by ${fmtInt(model.width * model.hidden)} weights (${fmtInt(model.hidden)}× reuse)</text>`;

    const colorFor = (status) => status === 'keep' ? 'var(--sf-2)' : status === 'mixed' ? 'var(--sf-5)' : 'var(--sf-4)';
    const tiles = STAGES.map((item, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const tx = col * (tileW + 12);
      const ty = stripTop + row * (tileH + 10);
      const selected = item.id === activeStage;
      const color = colorFor(item.status);
      const count = item.count(model, batch);
      return `<g class="cf-stage-btn" data-stage="${item.id}" tabindex="0" role="button" aria-pressed="${selected}"
        aria-label="${item.name}: ${item.kept}">
        <rect x="${tx}" y="${ty}" width="${tileW}" height="${tileH}" rx="10"
              fill="color-mix(in oklch, ${color} ${selected ? 18 : 7}%, transparent)"
              stroke="${color}" stroke-width="${selected ? 2.2 : 1}"/>
        <text class="sf-text-strong" x="${tx + 10}" y="${ty + 22}">${item.name}</text>
        <text class="sf-mono sf-text-muted" x="${tx + 10}" y="${ty + 42}">${count > 0 ? `${fmtInt(count)} vals / block` : '0 needed for grad'}</text>
        <text class="sf-text-muted" x="${tx + 10}" y="${ty + 60}">${item.status === 'skip' ? 'block_delta dropped' : item.status === 'mixed' ? 'SiLU recomputed' : 'Stored in cache'}</text>
      </g>`;
    }).join('');

    plot.innerHTML = `<svg class="sf-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="Activation cache breakdown for ${model.label} at batch size ${batch}. Click any stage to inspect.">
      ${fanSvg}${tiles}
    </svg>`;

    plot.querySelectorAll('[data-stage]').forEach((node) => {
      const activate = () => { activeStage = node.dataset.stage; draw(); };
      node.addEventListener('click', activate);
      node.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); activate(); }
      });
    });

    const chosen = STAGES.find((item) => item.id === activeStage) || STAGES[0];
    detail.innerHTML = `<strong>${chosen.name} — <code>${chosen.kept}</code></strong><br>${level === 'expert' ? chosen.expert : chosen.simple}`;

    const blockMathVals = batch * (2 * model.width + 3 * model.hidden) + batch;
    const blockEngineVals = batch * (3 * model.width + 3 * model.hidden) + 2 * batch;
    const totalEngineBlockVals = model.blocks * blockEngineVals;
    stats.innerHTML = `
      <div class="sf-stat"><dt>Parameters (fixed)</dt><dd>${fmtInt(model.params)}</dd><span class="n">Does not grow with batch size</span></div>
      <div class="sf-stat"><dt>Math minimum / block</dt><dd>${fmtInt(blockMathVals)}</dd><span class="n">${level === 'expert' ? 'B(2D + 3F) + B' : `At batch ${batch}`}</span></div>
      <div class="sf-stat"><dt>All ${model.blocks} baseline cached blocks</dt><dd>${fmtInt(totalEngineBlockVals)}</dd><span class="n">${level === 'expert' ? 'L × (B(3D + 3F) + 2B) baseline (7 native caches keep extra tensors)' : 'Scales directly with B and blocks'}</span></div>`;
  }

  stage.querySelectorAll('[data-model]').forEach((btn) => btn.addEventListener('click', () => { modelKey = btn.dataset.model; draw(); }));
  stage.querySelectorAll('[data-batch]').forEach((btn) => btn.addEventListener('click', () => { batch = Number(btn.dataset.batch); draw(); }));
  ctx.onLevelChange?.((next) => { level = next; draw(); });
  let lastW = 0;
  new ResizeObserver(([entry]) => {
    const nextW = Math.round(entry.contentRect.width);
    if (lastW && Math.abs(nextW - lastW) > 8) requestAnimationFrame(draw);
    lastW = nextW;
  }).observe(plot);
  draw();
}
