// Schematic of the hardware method: correctness first, then a profile with five views instead of
// one score. Glyphs show shapes only; nothing here is measured.
const SCHEMATIC = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3h18v18H3z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-dasharray="3 3"/></svg>';
const ICON = {
  net: '<circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="19" cy="12" r="2"/><circle cx="12" cy="12" r="2"/><path d="M7 6.8 10.2 11M7 17.2 10.2 13M14 12h3"/>',
  check: '<path d="M12 3 4 6v6c0 4.4 3.4 8 8 9 4.6-1 8-4.6 8-9V6z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
  clock: '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 2M9 2h6"/>',
  cross: '<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6m0-6-6 6"/>',
};
const FACETS = [
  { id: 'roof', title: { simple: 'Close to its own roof?', expert: 'Fraction of the measured roof' },
    text: { simple: 'Each result is compared with the limit measured on the same machine, its roof, not with the number on the box.',
      expert: 'Each result as a fraction of the machine\'s own roof, built from output-checked probes for the same number format, never from an advertised peak.' },
    glyph: '<path class="g-roof" d="M8 52 L44 16 L112 16"/><path class="g-dash" d="M70 44 V18"/><circle class="g-dot" cx="70" cy="46" r="4.5"/>' },
  { id: 'tuned', title: { simple: 'Plain versus tuned', expert: 'Naive versus tuned' },
    text: { simple: 'How much a carefully tuned engine gains over a plain one on the same machine, such as an educational and an optimized engine.',
      expert: 'The ratio between straightforward and optimized implementations of the same graph on one machine, for example the educational and optimized engines of one language.' },
    glyph: '<rect class="g-bar is-a" x="30" y="34" width="20" height="22" rx="4"/><rect class="g-bar is-b" x="70" y="12" width="20" height="44" rx="4"/><path class="g-base" d="M16 56 H104"/>' },
  { id: 'spread', title: { simple: 'Spread between engines', expert: 'Spread across engines' },
    text: { simple: 'How far apart the correct engines land on one machine, which shows how much the speed depends on how the code is written.',
      expert: 'The dispersion of results across engines for one machine and scenario; a wide spread shows how much the result depends on the implementation.' },
    glyph: '<path class="g-base" d="M12 34 H108"/><circle class="g-dot" cx="22" cy="34" r="4"/><circle class="g-dot" cx="38" cy="34" r="4"/><circle class="g-dot" cx="47" cy="34" r="4"/><circle class="g-dot" cx="61" cy="34" r="4"/><circle class="g-dot" cx="80" cy="34" r="4"/><circle class="g-dot" cx="98" cy="34" r="4"/><path class="g-dash" d="M22 20 H98 M22 16 V24 M98 16 V24"/>' },
  { id: 'growth', title: { simple: 'Growth with size', expert: 'Scaling with size' },
    text: { simple: 'How speed changes as the batch or the network grows: small batches lean on memory, large batches on arithmetic.',
      expert: 'Throughput as the batch and the network grow; batch size moves the work between memory-bound and compute-bound, which is measured per engine and machine, never assumed.' },
    glyph: '<path class="g-base" d="M12 56 H108 M12 56 V8"/><path class="g-line is-a" d="M14 52 C40 50 52 30 70 22 S100 14 106 13"/>' },
  { id: 'cross', title: { simple: 'Where the GPU overtakes', expert: 'CPU–GPU crossover' },
    text: { simple: 'From which size on the graphics card is faster than the CPU, if it ever is.',
      expert: 'The problem size at which a GPU route first beats a CPU route on the same machine, if it does within the measured range.' },
    glyph: '<path class="g-base" d="M12 56 H108 M12 56 V8"/><path class="g-line is-a" d="M14 30 C40 28 70 27 106 26"/><path class="g-line is-b" d="M14 50 C40 44 60 30 106 10"/><circle class="g-dot" cx="57" cy="28" r="4"/>' },
];

export default function mount(stage, ctx = {}) {
  let level = ctx.level || 'simple', current = 0;
  const svg = (inner, cls = 'hpf-ico') => `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true">${inner}</svg>`;
  stage.classList.add('sf', 'hpf');
  stage.innerHTML = `
    <div class="sf-head"><p class="sf-title">Correct first, then a profile</p><span class="sf-tag">${SCHEMATIC}Schematic: no values</span></div>
    <ol class="hpf-flow">
      <li class="hpf-step">${svg(ICON.net)}<span data-k="s1"></span></li>
      <li class="hpf-step is-gate">${svg(ICON.check)}<span data-k="s2"></span></li>
      <li class="hpf-step">${svg(ICON.clock)}<span data-k="s3"></span></li>
    </ol>
    <p class="hpf-fail">${svg(ICON.cross)}<span data-k="fail"></span></p>
    <ul class="hpf-facets">${FACETS.map((f, i) => `<li><button type="button" class="hpf-facet" data-i="${i}" aria-pressed="false">
      <svg class="hpf-glyph" viewBox="0 0 120 64" aria-hidden="true">${f.glyph}</svg><span class="hpf-name" data-k="t${i}"></span></button></li>`).join('')}</ul>
    <p class="hpf-detail sf-panel" aria-live="polite"></p>`;
  const k = (key) => stage.querySelector(`[data-k="${key}"]`);
  const detail = stage.querySelector('.hpf-detail');

  function render() {
    const S = level === 'expert';
    k('s1').textContent = S ? 'Fourteen engines run the same graph on one machine' : 'Fourteen engines run the same network';
    k('s2').textContent = S ? 'Every result is checked against the reference' : 'Every answer is checked against the reference';
    k('s3').textContent = S ? 'Only then are the timings scored' : 'Only then does its speed count';
    k('fail').textContent = S ? 'A run that fails a check is reported as unqualified with its reasons, never as fast.' : 'An answer that fails a check is shown as not counting (unqualified), with the reason: a wrong answer is never fast.';
    FACETS.forEach((f, i) => { k(`t${i}`).textContent = f.title[level] || f.title.simple; });
    stage.querySelectorAll('.hpf-facet').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.i) === current)));
    const f = FACETS[current];
    const title = f.title[level] || f.title.simple;
    detail.innerHTML = `<strong>${/[.?!]$/.test(title) ? title : title + '.'}</strong> ${f.text[level] || f.text.simple}`;
  }
  stage.querySelectorAll('.hpf-facet').forEach((b) => {
    const pick = () => { current = Number(b.dataset.i); render(); };
    b.addEventListener('click', pick);
    b.addEventListener('focus', pick);
    b.addEventListener('pointerenter', pick);
  });
  ctx.onLevelChange?.((l) => { level = l; render(); });
  render();
}
