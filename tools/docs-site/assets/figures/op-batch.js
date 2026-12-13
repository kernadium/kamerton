// A batch of four evenings: each evening's own downhill arrow for Dad's two weights (its raw gradient, reversed),
// their average (the batch), and then the step: the data part from the averaged gradient and weight decay as its own
// arrow. Averages raw gradients, never the methods' updates (Expert shows the difference).
import * as core from './op-core.js';
import { el, esc, lv, prov, readFacts, segmented } from './kit.js';

const R = Math.fround;

export default function mount(stage, ctx = {}) {
  const facts = readFacts('optimizer-toy');
  const state = { where: 'slope', method: 'adamw', decay: 0.1 };
  stage.classList.add('op', 'op-batch');
  const fields = [
    segmented({ label: 'Where Dad’s weights are', options: [{ value: 'slope', label: 'On the slope' }, { value: 'plateau', label: 'On the flat ground' }], get: () => state.where, set: (v) => { state.where = v; paint(); } }),
    segmented({ label: 'Method', options: [{ value: 'gd', label: 'Gradient descent' }, { value: 'adamw', label: 'AdamW' }], get: () => state.method, set: (v) => { state.method = v; paint(); } }),
    segmented({ label: 'Weight decay', options: [{ value: 0, label: 'off' }, { value: 0.1, label: '0.1' }], get: () => state.decay, set: (v) => { state.decay = v; paint(); } }),
  ];
  const controls = el('div', { class: 'op-controls' });
  fields.forEach((f) => controls.append(f.wrap));
  const panels = el('div', { class: 'op-batch-panels' });
  const text = el('div', { class: 'op-batch-text' });
  const note = el('p', { class: 'op-note' });
  stage.append(controls, panels, text, note);

  function arrow(x1, y1, x2, y2, cls, label, lx, ly) {
    const len = Math.hypot(x2 - x1, y2 - y1);
    const head = len > 6 ? `<path class="op-ah ${cls}" d="M0,0 L-8,-4 L-8,4 Z" transform="translate(${x2},${y2}) rotate(${Math.atan2(y2 - y1, x2 - x1) * 180 / Math.PI})"/>` : '';
    return `<line class="op-arrow ${cls}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>${head}${label ? `<text class="op-arrow-label" x="${lx ?? x2}" y="${ly ?? y2}">${esc(label)}</text>` : ''}`;
  }

  // One panel: arrows from the current weights, drawn to one scale, each with a short tag at its tip and a key below.
  function panel(title, vectors, unit) {
    const S = 260;
    const c = S / 2;
    const maxLen = Math.max(1e-30, ...vectors.map((v) => Math.hypot(v.x, v.y)));
    const k = (S * 0.38) / maxLen;
    let body = `<circle class="op-origin" cx="${c}" cy="${c}" r="4"/>`;
    const tips = [];
    for (const v of vectors) {
      const x2 = c + v.x * k;
      const y2 = c - v.y * k;
      const len = Math.hypot(x2 - c, y2 - c);
      body += arrow(c, c, x2, y2, v.cls, '');
      if (len >= 3) {
        const ang = Math.atan2(y2 - c, x2 - c);
        let tx = x2 + Math.cos(ang) * 12;
        let ty = y2 + Math.sin(ang) * 12 + 4;
        for (const t of tips) if (Math.hypot(t[0] - tx, t[1] - ty) < 14) ty += 14;
        tips.push([tx, ty]);
        body += `<text class="op-arrow-tag" x="${tx}" y="${ty}" text-anchor="middle">${esc(v.tag)}</text>`;
      }
    }
    const key = vectors.map((v) => `<li><span class="op-key ${v.cls}"></span><b>${esc(v.tag)}</b> ${esc(v.label)} <span class="op-num">${fmt(Math.hypot(v.x, v.y))}</span>${Math.hypot(v.x, v.y) * k < 3 ? ` <em>${lv('(too short to draw)', '(< 3 px)')}</em>` : ''}</li>`).join('');
    return `<figure class="op-view op-batch-panel"><p class="op-map-title">${title}</p><svg viewBox="0 0 ${S} ${S}" role="img" aria-label="${esc(title.replace(/<[^>]+>/g, ''))}"><line class="op-axisline" x1="0" x2="${S}" y1="${c}" y2="${c}"/><line class="op-axisline" x1="${c}" x2="${c}" y1="0" y2="${S}"/><text class="op-tick" x="${S - 4}" y="${c - 6}" text-anchor="end">film →</text><text class="op-tick" x="${c + 6}" y="12">rain ↑</text>${body}</svg><ul class="op-key-list">${key}</ul><figcaption>${unit}</figcaption></figure>`;
  }

  function paint() {
    fields.forEach((f) => f.paint());
    const s = core.sceneStart(facts.toy, state.where);
    const W = s.W.map((r) => r.slice());
    const b = s.b.slice();
    const per = core.eveningTerms(W, b);
    const avg = core.lossAndGradient(W, b);
    const g = [avg.gW[0][0], avg.gW[0][1]];
    const lr = facts.settings.rates[state.method];
    const wd = R(state.decay);
    // the step itself, with the project's formulas, from a fresh optimizer state
    const W1 = W.map((r) => r.slice());
    core.step(state.method, W1, b.slice(), avg.gW, avg.gb, core.newState(), R(lr), wd, s.learnW, s.learnB);
    const total = [W1[0][0] - W[0][0], W1[0][1] - W[0][1]];
    const decayPart = [-(R(lr * wd)) * W[0][0], -(R(lr * wd)) * W[0][1]];
    const dataPart = [total[0] - decayPart[0], total[1] - decayPart[1]];
    const slopes = per.map((p, i) => ({ x: -p.gW[0][0], y: -p.gW[0][1], cls: 'is-evening', tag: String(i + 1), label: core.EVENING_NAMES[i] }));
    slopes.push({ x: -g[0], y: -g[1], cls: 'is-batch', tag: 'avg', label: 'average of the four (the batch)' });
    const stepsV = [{ x: dataPart[0], y: dataPart[1], cls: 'is-data', tag: 'A', label: 'from the evenings' }];
    if (wd > 0) stepsV.push({ x: decayPart[0], y: decayPart[1], cls: 'is-decay', tag: 'B', label: 'from decay' });
    stepsV.push({ x: total[0], y: total[1], cls: 'is-step', tag: wd > 0 ? 'A+B' : 'step', label: 'the step taken' });
    const gl = Math.hypot(...g);
    panels.innerHTML = panel(lv('Downhill for each evening, and their average', 'Per-evening −∇ and the batch mean'), slopes, lv('All drawn to one scale; the numbers are the lengths.', `One scale; |mean ∇| = ${fmt(gl)}.`))
      + panel(lv('The step Dad’s weights take', 'Δw: data part, decay, total'), stepsV, lv(`Drawn to its own scale. Learning rate ${lr.toPrecision(3)}.`, `One scale; |Δw| = ${fmt(Math.hypot(...total))}, η = ${lr.toPrecision(3)}, λ = ${state.decay}.`));
    // Expert: averaging AdamW's per-evening updates is a different step
    let contrast = '';
    if (state.method === 'adamw') {
      const each = per.map((p) => {
        const Wi = W.map((r) => r.slice());
        core.step('adamw', Wi, b.slice(), p.gW, p.gb, core.newState(), R(lr), 0, s.learnW, s.learnB);
        return [Wi[0][0] - W[0][0], Wi[0][1] - W[0][1]];
      });
      const mean = [0, 1].map((i) => (each[0][i] + each[1][i] + each[2][i] + each[3][i]) / 4);
      contrast = `<p data-level="expert">Averaging the four evenings’ own AdamW steps instead would give Δw = (${fmt(mean[0])}, ${fmt(mean[1])}), not the data part (${fmt(dataPart[0])}, ${fmt(dataPart[1])}): AdamW’s update is not linear in the gradient, so the batch must average the raw gradients first.</p>`;
    }
    const lens = slopes.slice(0, 4).map((v) => Math.hypot(v.x, v.y));
    const top = Math.max(...lens);
    const strong = lens.filter((l) => l >= 0.01 * top).length;
    const lead = strong === 1
      ? `Only one evening really pushes here: ${esc(core.EVENING_NAMES[lens.indexOf(top)])}. On the other three Dad is already right and sure, so their arrows are too short to draw, and the average is a quarter of that one push.`
      : 'The evenings push in different directions, and the batch follows their average.';
    const how = state.method === 'gd' ? 'Gradient descent steps the learning rate times the average' : 'AdamW turns the average into a step of about its learning rate in each weight';
    text.innerHTML = `<p>${lv(state.where === 'plateau'
      ? `On the flat ground every arrow is tiny: the average is only ${fmt(gl)} long. ${state.method === 'gd' ? 'Gradient descent’s step is the learning rate times that, so Dad hardly moves.' : 'AdamW still takes a step of about its learning rate, because it divides by the typical size of the slope.'}`
      : `${lead} ${how}${wd > 0 ? '; decay adds its own small pull towards zero.' : '.'}`,
      `Batch gradient = mean of the four per-example raw gradients (mean log loss); |∇| = ${fmt(gl)}. Decoupled decay, −ηλw, is added after the method’s update and is not part of the loss surface.`)}</p>${contrast}`;
    note.innerHTML = `${prov('derived')} ${lv('Same FP32 formulas as the other figures: one step from a fresh optimizer.', 'One step of op-core.js from zero optimizer state.')}`;
  }
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const fmt = (v) => {
    if (v === 0) return '0';
    if (Math.abs(v) >= 0.01) return v.toPrecision(3).replace('-', '−');
    const [m, e] = v.toExponential(2).split('e');
    return `${m.replace('-', '−')} × 10${String(Number(e)).split('').map((c) => SUP[c]).join('')}`;
  };
  paint();
  ctx.onLevelChange?.(() => {});
}
