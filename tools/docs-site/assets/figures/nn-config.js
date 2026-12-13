// The model calculator: choices on one side, three live readouts (memory, fit and advice, speed)
// on the other. Every option shows the difference it would make before it is picked; picking
// animates the total and marks the parts that changed. The maths is labs/configurator.mjs (on
// top of the tested labs/model.mjs) and the readouts are built in nn-config-views.js; this file
// owns the controls. The controls are built once and updated in place, so a slider keeps its
// drag and a field keeps its focus while the numbers change around it.
import {
  OPTIMIZERS, PRECISIONS, STATE_AS_OPTIMIZER, chosenDevice, configuredMemory, decodeChoices, defaultChoices,
  encodeChoices, hardwareType, matchingPrecision, optionDifferences, optionRule, storage, typeStatus,
} from '../labs/configurator.mjs';
import {esc, exactValues, lv, reduced, stopSlider, toggle, tooltip, uid} from './kit.js';
import {grouped, size} from './kit-format.js';
import {
  FORMAT, INSTRUCTION, ROLE_TEXT, TYPES, VERDICT, adviceCard, badge, details, liveSummary, memoryCard,
  pinnedBar, shownRoles, signed, snapshot, speedCard, statusBadge,
} from './nn-config-views.js';

const OPTIMIZER_TEXT = {
  adamw32: ['AdamW', '32-bit state'], hybrid_blockwise_adamw8bit: ['AdamW 8-bit', 'blockwise state'],
  muon_hybrid32: ['Muon', '32-bit momentum'], muon_hybrid_blockwise8bit: ['Muon 8-bit', 'blockwise momentum'],
};
const TASK_TEXT = {
  training: ['Training', 'forward, backward, update'], gradients: ['Gradients only', 'forward and backward'],
  inference: ['Inference', 'forward only'],
};
const PRECISION_TEXT = {
  mixed_bf16: ['Mixed BF16', lv('the project\'s choice', 'FP32 masters, BF16 compute')],
  fp32: ['FP32 throughout', lv('every part in FP32', 'all roles FP32')],
  fp8: ['FP8 compute', lv('estimate only', 'E4M3 weights and activations')],
  int4_weights: ['4-bit weights', lv('estimate only', 'INT4 working, BF16 activations')],
};
const STOPS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536];
const SAMPLE_NETWORKS = [
  {id: 'tiny', name: 'Tiny trace', inputWidth: 2, width: 64, intermediateWidth: 65, blocks: 1, outputWidth: 2, outputBias: true, loss: 'mse'},
  {id: 'conformance', name: 'Conformance 2a', inputWidth: 64, width: 64, intermediateWidth: 170, blocks: 3, outputWidth: 64, outputBias: false, loss: 'mse'},
  {id: 'fashion', name: 'Fashion-MNIST', inputWidth: 784, width: 64, intermediateWidth: 128, blocks: 2, outputWidth: 10, outputBias: true, loss: 'cross_entropy'},
];
const SHAPE = [
  ['inputWidth', 'Input width', 'i'], ['width', 'Model width', 'd'], ['intermediateWidth', 'Intermediate width', 'f'],
  ['blocks', 'Blocks', 'L'], ['outputWidth', 'Output width', 'o'],
];
const sign = (bytes) => (bytes > 0n ? 'up' : bytes < 0n ? 'down' : 'same');
const weightCount = (count) => (count >= 1000000n
  ? lv(`${(Number(count) / 1e6).toPrecision(3)} million weights`, `${(Number(count) / 1e6).toPrecision(3)} M parameters`)
  : lv(`${grouped(count)} weights`, `${grouped(count)} parameters`));

function presetsFrom(declarations) {
  const benchmark = (declarations.network_profiles ?? []).map((profile) => ({
    id: profile.network_id, name: profile.network_id.replace(/^network_(\d+)$/, 'Network $1'), benchmark: true,
    inputWidth: profile.input_width, width: profile.model_width, intermediateWidth: profile.intermediate_width,
    blocks: profile.block_count, outputWidth: profile.output_width, outputBias: Boolean(profile.output_bias), loss: 'mse',
  }));
  if (!benchmark.length) throw new Error('the calculator needs the benchmark network profiles');
  return [...benchmark, ...SAMPLE_NETWORKS];
}

export default async function mount(stage, ctx = {}) {
  const declarations = await ctx.data('declarations.json');
  const inputs = {
    rules: await ctx.data('configurator-rules.json'), hardware: await ctx.data('hardware.json'),
    implemented: declarations.implemented_compute_dtypes, previous: null, width: 640,
  };
  const presets = presetsFrom(declarations);
  const start = defaultChoices(presets[0]);
  let choices = decodeChoices(location.hash, start);
  const motion = !reduced(ctx);

  stage.classList.add('cfg');
  // The readouts stick only within the two-column part; the full-width details follow it, so the
  // panel scrolls away with its own section and never lies over them.
  stage.innerHTML = `<div class="cfg-main"><div class="cfg-choices" role="group" aria-labelledby="cfg-h-choices"></div>
    <aside class="cfg-readouts" aria-label="Live readouts"></aside></div>
    <section class="cfg-details" aria-label="Every part in detail"></section>
    <button type="button" class="cfg-pinned" hidden></button>
    <p class="k-sr" aria-live="polite" aria-atomic="true"></p>`;
  const $ = (selector) => stage.querySelector(selector);
  const pane = $('.cfg-choices');
  const live = $('[aria-live]');
  const tip = tooltip(stage);
  exactValues(stage, tip);

  const commit = (next) => {
    const blocked = Object.entries(next).some(([key, value]) => key in ROLE_TEXT && optionRule(choices, key, value, inputs.rules)?.verdict === 'not_possible');
    if (blocked) return;
    choices = {...choices, ...next};
    try { history.replaceState(history.state, '', `#${encodeChoices(choices)}`); } catch { /* a page opened from disk may refuse */ }
    render(true);
  };

  // ---- controls, built once each and updated in place ----
  const built = new Map();
  const once = (key, create) => {
    if (!built.has(key)) built.set(key, create());
    return built.get(key);
  };

  function optionField(key) {
    const field = document.createElement('div');
    field.className = 'k-field cfg-field';
    field.dataset.key = key;
    const id = uid('cfg');
    field.innerHTML = `<div class="k-field-head"><span class="k-label" id="${id}"></span></div><div class="k-seg" role="radiogroup" aria-labelledby="${id}"></div><p class="k-hint" hidden></p>`;
    const group = field.querySelector('.k-seg');
    const itemOf = (button) => field.items[Number(button.dataset.index)];
    group.addEventListener('click', (event) => {
      const button = event.target.closest('.k-opt');
      if (!button || button.getAttribute('aria-disabled') === 'true') return;
      const item = itemOf(button);
      commit(item.apply ?? {[key]: item.value});
    });
    group.addEventListener('keydown', (event) => {
      const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key];
      if (!step) return;
      event.preventDefault();
      // Arrows move through every option; a refused one takes the focus (and shows its reason)
      // without being chosen.
      const all = [...group.children];
      const at = all.includes(document.activeElement) ? all.indexOf(document.activeElement) : all.findIndex((node) => node.getAttribute('aria-checked') === 'true');
      const next = all[(Math.max(0, at) + step + all.length) % all.length];
      next.focus();
      if (next.getAttribute('aria-disabled') !== 'true') next.click();
    });
    const reason = (button) => {
      const rule = itemOf(button)?.rule;
      return rule ? [`<span class="k-tip-name">${VERDICT[rule.verdict]}</span><strong>${esc(rule.title)}</strong>${lv(esc(rule.guided), esc(rule.expert))}`] : null;
    };
    const show = (button) => { const content = button && reason(button); if (content) tip.show(button, ...content); };
    group.addEventListener('pointerover', (event) => { if (event.pointerType === 'mouse') show(event.target.closest('.k-opt')); });
    group.addEventListener('pointerout', (event) => { if (event.pointerType === 'mouse' && !event.relatedTarget?.closest?.('.k-opt')) tip.hide(); });
    group.addEventListener('focusin', (event) => show(event.target.closest('.k-opt')));
    group.addEventListener('focusout', () => tip.hide());
    return field;
  }

  // Fill a field's options. Buttons are kept and only their contents change, so a focused
  // option stays focused after it is chosen.
  function fillOptions(field, {label, help = null, items, columns = 0, mini = false}) {
    field.items = items;
    field.querySelector('.k-label').innerHTML = label;
    const group = field.querySelector('.k-seg');
    group.className = `k-seg${mini ? ' k-seg-mini' : ''}${columns ? ' cfg-grid' : ''}`;
    if (columns) group.style.setProperty('--cols', String(columns)); else group.style.removeProperty('--cols');
    const current = configuredMemory(choices).total;
    const plain = items.filter((item) => !item.apply).map((item) => item.value);
    const differences = new Map(optionDifferences(choices, field.dataset.key, plain).map((entry) => [entry.option, entry.difference]));
    while (group.children.length > items.length) group.lastElementChild.remove();
    items.forEach((item, index) => {
      const button = group.children[index] ?? group.appendChild(Object.assign(document.createElement('button'), {type: 'button'}));
      const difference = item.apply ? configuredMemory({...choices, ...item.apply}).total - current : differences.get(item.value);
      const on = item.on ?? choices[field.dataset.key] === item.value;
      const verdict = item.rule?.verdict;
      button.dataset.index = String(index);
      button.className = `k-opt${verdict ? ` v-${verdict}` : ''}`;
      button.setAttribute('role', 'radio');
      button.setAttribute('aria-checked', String(on));
      button.tabIndex = on ? 0 : -1;
      button.toggleAttribute('data-verdict', Boolean(verdict));
      if (verdict === 'not_possible') button.setAttribute('aria-disabled', 'true'); else button.removeAttribute('aria-disabled');
      const reason = item.rule ? `${VERDICT[verdict]}: ${item.rule.title}. ${item.rule.guided}` : '';
      button.setAttribute('aria-description', [on ? '' : `${signed(difference)} compared with the current choice`, reason].filter(Boolean).join('. '));
      const html = `<span class="k-opt-main">${item.label}</span>${item.sub ? `<span class="k-opt-sub">${item.sub}</span>` : ''}`
        + `<span class="k-delta" data-sign="${on ? 'none' : sign(difference)}">${on ? '<span class="k-sr">selected</span>' : signed(difference)}</span>${item.badges ?? ''}`;
      if (button.innerHTML !== html) button.innerHTML = html;
    });
    const hint = field.querySelector('.k-hint');
    hint.hidden = !help;
    if (help && hint.innerHTML !== help) hint.innerHTML = help;
    return field;
  }

  const options = (key, spec) => fillOptions(once(key, () => optionField(key)), spec);
  const heading = (key, text) => once(`h-${key}`, () => Object.assign(document.createElement('h2'), {className: 'cfg-heading', textContent: text}));

  function typeItems(role) {
    const device = chosenDevice(choices, inputs.hardware);
    const list = role === 'optimizer_state' ? [STATE_AS_OPTIMIZER, ...TYPES] : TYPES;
    return list.map((value) => {
      if (value === STATE_AS_OPTIMIZER) return {value, label: 'As stored', sub: 'by the optimizer', badges: badge('ok', 'exact')};
      const format = FORMAT.get(value);
      let badges = statusBadge(typeStatus(value, inputs.implemented));
      // Only a published answer is shown on the tile; "not published" stays in the Speed panel.
      const status = device?.instructions?.[hardwareType(value, inputs.hardware.types)]?.matrix?.status;
      if (role === 'working' && (status === 'native' || status === 'none')) badges += badge(`instr i-${status}`, `matrix: ${INSTRUCTION[status]}`);
      return {value, label: format.shortLabel, sub: format.bitsLabel, rule: optionRule(choices, role, value, inputs.rules), badges};
    });
  }

  function networkFields() {
    const preset = presets.find((entry) => choices.network !== 'custom' && SHAPE.every(([key]) => entry[key] === choices[key]) && entry.outputBias === choices.outputBias);
    const items = presets.map((entry) => ({
      value: entry.id, label: entry.name, on: preset?.id === entry.id, sub: weightCount(storage({...choices, ...entry}).parameters),
      apply: {network: entry.id, ...Object.fromEntries(SHAPE.map(([key]) => [key, entry[key]])), outputBias: entry.outputBias, loss: entry.loss},
    }));
    items.push({value: 'custom', label: 'Custom', sub: 'your own shape', on: !preset, apply: {network: 'custom'}});
    const field = options('network', {label: 'Network', columns: 3, items,
      help: lv('Networks 1 and 2 are the benchmark networks; the others are the small examples the tests use.', 'Networks 1 and 2 come from the benchmark profiles; the others are trace and conformance shapes.')});
    return preset ? [field] : [field, shapeFields()];
  }

  function numberField(key, label, symbol, scale = 1, unit = '') {
    return once(`n-${key}`, () => {
      const id = uid('n');
      const wrap = document.createElement('label');
      wrap.className = 'cfg-number';
      wrap.htmlFor = id;
      wrap.innerHTML = `<span>${label}${symbol ? ` <var>${symbol}</var>` : ''}${unit ? ` <small>${unit}</small>` : ''}</span><input id="${id}" type="number" inputmode="decimal" min="0" step="any">`;
      const input = wrap.querySelector('input');
      wrap.refresh = () => { if (document.activeElement !== input) input.value = choices[key] ? String(choices[key] / scale) : ''; };
      input.addEventListener('change', () => {
        const value = Number(input.value) * scale;
        const shape = SHAPE.some(([name]) => name === key);
        if (Number.isFinite(value) && value > 0) commit({[key]: shape ? Math.max(1, Math.round(value)) : value, ...(shape ? {network: 'custom'} : {})});
      });
      return wrap;
    });
  }

  function shapeFields() {
    const box = once('shape', () => {
      const element = document.createElement('div');
      element.className = 'cfg-numbers';
      const bias = toggle({label: 'Output bias', get: () => choices.outputBias, set: (value) => commit({outputBias: value, network: 'custom'})});
      element.append(...SHAPE.map(([key, label, symbol]) => numberField(key, label, symbol)), bias.el);
      element.paint = bias.paint;
      return element;
    });
    box.querySelectorAll('.cfg-number').forEach((field) => field.refresh());
    box.paint();
    return box;
  }

  function deviceFields() {
    const box = once('device-figures', () => {
      const element = document.createElement('div');
      element.className = 'cfg-numbers';
      const note = document.createElement('p');
      note.className = 'k-hint cfg-wide';
      note.innerHTML = lv('Your figures stay in this page\'s address and are never sent anywhere. The starting values are examples, not a real machine. Instructions for your device are not published here.', 'Kept in the address fragment only; starting values are the catalogue\'s examples; instruction support is "not published" for a custom device.');
      element.append(numberField('memoryBytes', 'Usable memory', '', 1e9, 'GB'), numberField('bandwidth', 'Memory bandwidth', '', 1e9, 'GB/s'),
        numberField('peak', 'Matrix peak', '', 1e12, 'trillion operations per second'), note);
      return element;
    });
    box.querySelectorAll('.cfg-number').forEach((field) => field.refresh());
    box.querySelector('.cfg-number:nth-child(3) span').innerHTML = `Matrix peak in ${FORMAT.get(choices.working).shortLabel} <small>trillion operations per second</small>`;
    return box;
  }

  const customDefaults = () => {
    const defaults = inputs.hardware.catalog?.custom_defaults ?? {};
    return {
      device: 'custom', memoryBytes: choices.memoryBytes ?? defaults.usable_bytes ?? null, bandwidth: choices.bandwidth ?? defaults.bandwidth_bytes_per_second ?? null,
      peak: choices.peak ?? (defaults.bf16_dense_matrix_mops_per_second ? defaults.bf16_dense_matrix_mops_per_second * 1e6 : null),
    };
  };

  function deviceField() {
    const current = chosenDevice(choices, inputs.hardware);
    const items = (inputs.hardware.catalog?.groups ?? []).flatMap((group) => group.devices.map((id) => {
      const device = inputs.hardware.devices.find((entry) => entry.id === id);
      return {value: id, label: esc(device.short), sub: esc(group.label), on: current?.id === id && choices.device !== 'custom', apply: {device: id}};
    }));
    items.push({value: 'custom', label: 'Your own figures', sub: 'typed in below', apply: choices.device === 'custom' ? {device: 'custom'} : customDefaults()});
    const help = inputs.hardware.available
      ? lv('Every figure comes from a cited source or a reading on our machine; a missing one says "not published". The device changes only the fit and the speed prediction.', 'Figures carry their provenance (published, measured, derived, example); missing ones read "not published". Memory needs do not depend on the device.')
      : lv('No device profiles are in the repository; type in your own figures to see a fit and a prediction.', 'No hardware settings available; a custom device works meanwhile.');
    return options('device', {label: 'Device', columns: 3, items, help});
  }

  function batchField() {
    const slider = once('batch', () => {
      const made = stopSlider({
        label: 'Batch: examples at once', stops: STOPS, min: 1, max: 1048576, majors: [1, 64, 1024, 16384],
        scale: [1, 64, 1024, 65536], get: () => choices.batch, set: (value) => commit({batch: value}),
        format: (value) => grouped(value), hintText: 'A whole number from 1 to 1,048,576.',
      });
      made.wrap.classList.add('cfg-field');
      made.wrap.paint = made.paint;
      return made.wrap;
    });
    slider.paint();
    return slider;
  }

  // The number types: one precision choice for the whole network, and each part's own type
  // behind it, opened when the choices do not match a precision.
  function typeFields() {
    const preset = matchingPrecision(choices);
    const roles = shownRoles(choices);
    const presetField = options('precision', {
      label: 'Precision', columns: 0,
      items: [...PRECISIONS.map((entry) => ({
        value: entry.id, label: PRECISION_TEXT[entry.id][0], sub: PRECISION_TEXT[entry.id][1], on: preset?.id === entry.id,
        apply: Object.fromEntries(Object.keys(ROLE_TEXT).map((role) => [role, entry[role]])),
      })), {value: 'parts', label: 'Part by part', sub: lv('set each type below', 'per-role types'), on: !preset, apply: {}}],
      help: lv('A precision sets every part at once; open the parts to set each type yourself.', 'Presets set all four roles; the per-role grids below override them.'),
    });
    const box = once('roles', () => {
      const element = document.createElement('details');
      element.className = 'cfg-roles';
      element.dataset.key = 'roles';
      element.innerHTML = `<summary>${lv('Each part\'s type', 'Per-role types')}</summary><div class="cfg-roles-body"></div>`;
      element.open = !matchingPrecision(choices);
      return element;
    });
    if (!preset) box.open = true;
    const body = box.querySelector('.cfg-roles-body');
    const wanted = roles.map((role) => options(role, {label: ROLE_TEXT[role][0], help: lv(ROLE_TEXT[role][1], ROLE_TEXT[role][2]), columns: 5, items: typeItems(role)}));
    place(body, wanted);
    return [presetField, box];
  }

  function renderChoices() {
    const header = once('choices-head', () => {
      const element = document.createElement('div');
      element.className = 'cfg-choices-head';
      element.innerHTML = `<h2 id="cfg-h-choices">${lv('Your choices', 'Configuration')}</h2><button type="button" class="cfg-link" data-action="reset">${lv('Start again', 'Reset')}</button>`;
      return element;
    });
    header.querySelector('[data-action="reset"]').hidden = encodeChoices(choices) === encodeChoices(start);
    const parts = [header, heading('network', 'The network'), ...networkFields()];
    parts.push(options('task', {label: 'Task', items: Object.entries(TASK_TEXT).map(([value, [label, sub]]) => ({value, label, sub}))}));
    parts.push(batchField());
    if (choices.task !== 'inference') {
      parts.push(options('loss', {label: 'Loss', mini: true, items: [
        {value: 'mse', label: lv('Squared error', 'MSE')}, {value: 'cross_entropy', label: lv('Class labels', 'Softmax cross-entropy')}]}));
    }
    parts.push(heading('types', 'Number types'), ...typeFields());
    if (choices.task !== 'inference') {
      parts.push(options('workingMode', {label: 'Working weights: stored or made again', items: [
        {value: 'stored', label: 'Stored', sub: 'kept between steps'}, {value: 'recomputed', label: 'Recomputed', sub: 'made from the masters'}],
      help: choices.working === choices.master ? lv('One copy only: the working weights are the masters themselves.', 'Single copy: the working type equals the master type.') : null}));
    }
    if (choices.task === 'training') {
      parts.push(heading('optimizer', 'The optimizer'));
      parts.push(options('optimizer', {label: 'Optimizer', columns: 2, items: OPTIMIZERS.map((value) => ({value, label: OPTIMIZER_TEXT[value][0], sub: OPTIMIZER_TEXT[value][1]})),
        help: lv('Muon is optional and chosen per engine.', 'Muon is optional, chosen per engine (hybrid: Muon for block matrices, AdamW for the rest).')}));
    }
    parts.push(heading('device', 'The device'), deviceField());
    if (choices.device === 'custom') parts.push(deviceFields());
    place(pane, parts);
  }

  // Put the wanted elements in order, moving only those out of place, so focus is not lost.
  function place(parent, wanted) {
    wanted.forEach((element, index) => {
      if (parent.children[index] !== element) parent.insertBefore(element, parent.children[index] ?? null);
    });
    while (parent.children.length > wanted.length) parent.lastElementChild.remove();
  }

  // ---- readouts and details ----
  const openKeys = (root) => new Set([...root.querySelectorAll('details[data-key][open]')].map((node) => node.dataset.key));
  const reopen = (root, keys) => root.querySelectorAll('details[data-key]').forEach((node) => { node.open = keys.has(node.dataset.key); });

  function render(changed = false) {
    const view = snapshot(choices, inputs);
    const shownBefore = $('.cfg-total .k-exact')?.dataset.exact;
    renderChoices();
    const readouts = $('.cfg-readouts');
    const keep = openKeys(stage);
    readouts.innerHTML = memoryCard(view) + adviceCard(view) + speedCard(view);
    inputs.width = $('.cfg-details').clientWidth || 640;
    $('.cfg-details').innerHTML = details(view);
    reopen(readouts, keep);
    reopen($('.cfg-details'), keep);
    summary.innerHTML = pinnedBar(view);
    summary.setAttribute('aria-label', `${liveSummary(view)} Back to the readouts.`);
    stage.querySelectorAll('.cfg-seg').forEach((segment) => tip.bind(segment, () => [`<span class="k-tip-name">${segment.dataset.tip}</span><strong>${size(BigInt(segment.dataset.bytes))}</strong><span>${segment.dataset.group}</span>`]));
    stage.querySelectorAll('.cfg-legend-name').forEach((name) => tip.bind(name, () => [lv(name.dataset.tipText, name.dataset.tipExpert)]));
    if (motion && shownBefore) countUp($('.cfg-total .k-exact'), Number(shownBefore), Number(view.memory.total));
    if (changed) live.textContent = liveSummary(view);
    inputs.previous = new Map([...view.memory.parts.fixed, ...view.memory.parts.grows, {id: 'temporary', bytes: view.memory.groups.temporary}].map((entry) => [entry.id, entry.bytes]));
    placeBar();
  }

  function countUp(node, from, to) {
    if (from === to) return;
    const started = performance.now();
    const frame = (now) => {
      const share = Math.min(1, (now - started) / 420);
      node.textContent = size(BigInt(Math.round(from + (to - from) * (1 - (1 - share) ** 3))));
      if (share < 1) requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }

  stage.addEventListener('click', (event) => {
    const action = event.target.closest('[data-action]')?.dataset.action;
    if (action === 'reset') commit({...start});
    if (action === 'enter-device') {
      commit(customDefaults());
      built.get('n-memoryBytes')?.querySelector('input').focus();
    }
  });

  // ---- the summary bar ----
  // Shown only while every readout card is scrolled out of view and the calculator still runs
  // past the bottom of the window, laid over the calculator's own column and nowhere else. The
  // details end with room for it, so it leaves before anything outside the calculator could lie
  // under it. A press brings the readouts back.
  const summary = $('.cfg-pinned');
  summary.addEventListener('click', () => $('.cfg-readouts .cfg-card').scrollIntoView({behavior: motion ? 'smooth' : 'auto', block: 'start'}));
  let queued = false;
  function placeBar() {
    queued = false;
    const header = document.querySelector('.site-header')?.getBoundingClientRect().bottom ?? 0;
    const cards = [...stage.querySelectorAll('.cfg-readouts .cfg-card')].map((card) => card.getBoundingClientRect());
    const area = stage.getBoundingClientRect();
    const seen = cards.some((card) => card.bottom > header && card.top < innerHeight);
    const passed = cards.some((card) => card.bottom <= header);
    const on = !seen && passed && area.bottom > innerHeight;
    summary.hidden = !on;
    summary.classList.toggle('is-on', on);
    document.documentElement.classList.toggle('cfg-bar-on', on);
    if (on) { summary.style.left = `${area.left}px`; summary.style.width = `${area.width}px`; }
  }
  const queueBar = () => { if (!queued) { queued = true; requestAnimationFrame(placeBar); } };
  addEventListener('scroll', queueBar, {passive: true});
  addEventListener('resize', queueBar);
  // A width change redraws the chart at its new size, so its text never shrinks below 12 px.
  new ResizeObserver(() => {
    const width = $('.cfg-details').clientWidth;
    const drawn = Number($('.cfg-curve')?.getAttribute('width') || 0);
    if (width && Math.abs(width - drawn) > 24) render();
    queueBar();
  }).observe(stage);
  addEventListener('hashchange', () => { choices = decodeChoices(location.hash, start); render(); });
  render();
}
