import {controls,element,output,table,note,plot} from './controls.mjs';

export function mountMuon(stage, reference) {
  const details=element('details');details.append(element('summary','Inspect the actual Muon working stores and ellipse geometry'));
  const panel=element('section');panel.dataset.exploration=stage.dataset.lab+'-muon';
  const fields=element('div','','lab-controls');fields.dataset.labControls='';
  const host=element('div','','lab-output');host.dataset.labOutput='';panel.append(fields,host);details.append(panel);stage.append(details);
  controls(panel,[{name:'iteration',label:'Normalized input / Newton–Schulz iteration',type:'range',value:0,min:0,max:reference.muon.frames.length-1,step:1}],configuration=>{
    host.replaceChildren();const frame=reference.muon.frames[configuration.iteration];
    table(host,['Canonical reference observation','Value'],[['Illustrative input',JSON.stringify(reference.muon.input)],['Stored working matrix',JSON.stringify(frame.working)],['Exact little-endian FP32 bytes',frame.binary32_hex],['Kernel coefficients',JSON.stringify(reference.muon.coefficients)],['Binary64 singular values (drawing only)',JSON.stringify(frame.singular_values_geometry)]]);
    plot(host,[reference.muon.frames.map(row=>row.singular_values_geometry[0]),reference.muon.frames.map(row=>row.singular_values_geometry[1])],['First singular value, geometry only','Second singular value, geometry only']);
    const namespace='http://www.w3.org/2000/svg';const svg=document.createElementNS(namespace,'svg');
    const extent=Math.max(1,...frame.singular_values_geometry)*1.1;svg.setAttribute('viewBox',`${-extent} ${-extent} ${2*extent} ${2*extent}`);
    svg.setAttribute('role','img');svg.setAttribute('aria-label','Principal-axis ellipse of the current working matrix; orientation is omitted');
    const ellipse=document.createElementNS(namespace,'ellipse');ellipse.setAttribute('cx','0');ellipse.setAttribute('cy','0');ellipse.setAttribute('rx',String(frame.singular_values_geometry[0]));ellipse.setAttribute('ry',String(frame.singular_values_geometry[1]));ellipse.setAttribute('fill','none');ellipse.setAttribute('stroke','#8058e9');ellipse.setAttribute('stroke-width','0.03');svg.append(ellipse);host.append(svg);
    note(host,reference.muon.geometry_scope+' The ellipse is shown in principal axes, not physical matrix orientation. The final working store is checked byte-for-byte against the public canonical orthogonalization entrypoint. Five approximate iterations are not an exact polar decomposition.');
  });
}
