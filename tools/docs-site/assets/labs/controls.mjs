/** Shared DOM mechanics only; the numerical models remain in their own leaves. */
export function element(tag, text = '', className = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

export function controls(stage, definitions, changed) {
  const host = stage.querySelector('[data-lab-controls]');
  const fields = {};
  for (const definition of definitions) {
    const label = element('label', definition.label);
    const field = definition.options ? element('select') : element('input');
    field.id = `${stage.dataset.lab || stage.dataset.exploration}-${definition.name}`;
    field.name = definition.name;
    label.htmlFor = field.id;
    if (definition.options) {
      for (const option of definition.options) {
        const choice = element('option', typeof option === 'string' ? option : option.label);
        choice.value = typeof option === 'string' ? option : option.value;
        field.append(choice);
      }
    } else {
      field.type = definition.type || 'number';
      for (const property of ['min', 'max', 'step']) if (definition[property] !== undefined) field[property] = definition[property];
    }
    if (field.type === 'checkbox') field.checked = Boolean(definition.value);
    else field.value = String(definition.value ?? '');
    label.append(field); host.append(label); fields[definition.name] = field;
  }
  const values = () => Object.fromEntries(Object.entries(fields).map(([name, field]) => [name,
    field.type === 'checkbox' ? field.checked : field.type === 'number' || field.type === 'range' ?
      field.value === '' ? null : Number(field.value) : field.value]));
  const refresh = () => {
    try { changed(values()); stage.dataset.status = 'ready'; }
    catch (error) { output(stage).replaceChildren(element('p', `Control error: ${error.message}`, 'lab-error')); stage.dataset.status = 'error'; }
  };
  for (const field of Object.values(fields)) field.addEventListener('input', refresh);
  refresh();
  return {fields, values, refresh};
}

export const output = stage => stage.querySelector('[data-lab-output]');
export const note = (host, text) => host.append(element('p', text, 'lab-note'));

export function table(host, headings, rows) {
  const wrapper = element('div', '', 'lab-table');
  const grid = element('table');
  const header = element('tr');
  for (const heading of headings) header.append(element('th', heading));
  const head = element('thead'); head.append(header); grid.append(head);
  const body = element('tbody');
  for (const row of rows) {
    const line = element('tr');
    for (const value of row) line.append(element('td', String(value)));
    body.append(line);
  }
  grid.append(body); wrapper.append(grid); host.append(wrapper);
}

export function plot(host, series, labels) {
  const namespace = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(namespace, 'svg');
  svg.setAttribute('viewBox', '0 0 640 180');
  svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', labels.join('; '));
  const finite = series.flat().filter(Number.isFinite);
  if (!finite.length) { note(host, 'No numeric observations to plot.'); return; }
  const minimum = Math.min(...finite), maximum = Math.max(...finite);
  const span = maximum - minimum || 1;
  const colors = ['#8058e9', '#2375dc', '#008574', '#be5a15'];
  series.forEach((values, ordinal) => {
    const coordinates = values.map((value, index) => [20 + index * 600 / Math.max(1, values.length - 1), 160 - (value - minimum) * 140 / span]);
    const line = document.createElementNS(namespace, 'polyline');
    line.setAttribute('points', coordinates.map(point => point.join(',')).join(' '));
    line.setAttribute('fill', 'none'); line.setAttribute('stroke', colors[ordinal % colors.length]); line.setAttribute('stroke-width', '2'); svg.append(line);
    for (const [horizontal, vertical] of coordinates) {
      const point = document.createElementNS(namespace, 'circle');
      point.setAttribute('cx', String(horizontal)); point.setAttribute('cy', String(vertical)); point.setAttribute('r', '3');
      point.setAttribute('fill', colors[ordinal % colors.length]); svg.append(point);
    }
  });
  host.append(svg);
  note(host, labels.join(' · ') + '. Points are the displayed values; connecting lines are visual guides.');
}

export function button(host, label, clicked) {
  const control = element('button', label); control.type = 'button';
  control.addEventListener('click', clicked); host.append(control); return control;
}

/** Ask the local reference service, which only the preview command serves; static pages say so. */
export async function previewQuery(query){
  const service=globalThis.KAMERTON_PREVIEW;
  if(!service)throw new Error('The local reference service runs only under the documentation preview command');
  return service.query(String(query));
}
