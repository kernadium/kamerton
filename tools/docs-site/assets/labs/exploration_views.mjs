import {controls,element,output,table,note,plot,button,previewQuery} from './controls.mjs';

const variants=['adamw32','hybrid_blockwise_adamw8bit','muon_hybrid32','muon_hybrid_blockwise8bit'];

function heatmap(host, values, edge, minimum, maximum, label) {
  const namespace='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(namespace,'svg');svg.setAttribute('viewBox',`0 0 ${edge*24} ${edge*24}`);
  svg.setAttribute('role','img');svg.setAttribute('aria-label',label);
  values.forEach((value,index)=>{
    const cell=document.createElementNS(namespace,'rect');
    cell.setAttribute('x',String(index%edge*24));cell.setAttribute('y',String((edge-1-Math.floor(index/edge))*24));
    cell.setAttribute('width','24');cell.setAttribute('height','24');
    const fraction=(value-minimum)/(maximum-minimum||1);
    cell.setAttribute('fill',`rgb(${Math.round(35+180*fraction)} ${Math.round(110-50*fraction)} ${Math.round(200-90*fraction)})`);
    const title=document.createElementNS(namespace,'title');title.textContent=`point ${index}: ${value}`;cell.append(title);svg.append(cell);
  });
  host.append(element('h4',label),svg);
  note(host,`Actual sampled values; one cell per point, no interpolated measurements. Shared color limits: ${minimum} to ${maximum}. Vertical coordinate increases upward.`);
}

function present(host, result, operation, step) {
  host.replaceChildren();
  if(operation==='landscape'){
    const values=result.surface.map(point=>point.displayed_sum);
    heatmap(host,values,result.grid_edge,Math.min(...values),Math.max(...values),'Two-weight surface over coordinates −2 to 2');
    const point=result.path[Math.min(step,result.path.length-1)];
    table(host,['Selected actual update','Value'],Object.entries(point));
    plot(host,[result.path.map(point=>point.network_loss),result.path.map(point=>point.displayed_sum)],['Network MSE','Network MSE plus explicit artificial dip']);
    note(host,'Only the two coefficients in the first block up-projection row receive gradients; every other parameter is held and weight decay is zero. The synthetic compact dip is centered at (0.5, −0.5). It is not a network operation, benchmark case or normative loss definition. Its explicitly added derivatives feed the canonical reference optimizer.');
  }else{
    const before=result.before.prediction.map(row=>row[1]),after=result.after.prediction.map(row=>row[1]);
    const minimum=Math.min(...before,...after),maximum=Math.max(...before,...after);
    heatmap(host,before,result.before.grid_edge,minimum,maximum,'Before the explicit 64-update fit: second output');
    heatmap(host,after,result.after.grid_edge,minimum,maximum,'After the explicit 64-update fit: second output');
    plot(host,[result.history.map(row=>row.loss)],['Actual loss before each of 64 updates on the same two fictional rows']);
    const observed=result.history[Math.min(step,result.history.length-1)];
    table(host,['Selected update','Actual reference observation'],[['Step',observed.step],['Loss',observed.loss],['Prediction on the two training rows',JSON.stringify(observed.prediction)]]);
    note(host,'The maps probe a grid of two input values from 0 to 1. There is no target rule on the unseen grid: these are predictions, not accuracy or proof of generalization. Only the two stated fictional training rows are fitted. Scores are unconstrained, not probabilities. This is not Fashion-MNIST or a learning-quality passmark.');
  }
  note(host,`Variant ${result.optimizer}; learning rate ${result.learning_rate}. This local fictional demonstration has no engine timing, device qualification, tuning or optimizer ranking.`);
}

export function mountExploration(stage, operation) {
  const details=element('details');details.append(element('summary',operation==='landscape'?'Explore a two-weight landscape and artificial dip':'Run an explicit longer fictional fit and inspect prediction maps'));
  const panel=element('section');panel.dataset.exploration=stage.dataset.lab+'-explore';
  const fields=element('div','','lab-controls');fields.dataset.labControls='';
  const host=element('div','','lab-output');host.dataset.labOutput='';
  panel.append(fields,host);details.append(panel);stage.append(details);
  let result;
  const controller=controls(panel,[
    {name:'optimizer',label:'Explicit canonical optimizer',options:variants,value:'adamw32'},
    {name:'rate',label:'Learning rate (0 < rate ≤ 0.1)',value:0.03,min:0.0001,max:0.1,step:'any'},
    ...(operation==='landscape'?[
      {name:'depth',label:'Artificial dip depth',value:0,min:0,max:2,step:0.1},
      {name:'width',label:'Artificial dip width',value:1,min:0.25,max:3,step:0.25},
    ]:[]),
    {name:'step',label:'Recorded update / seek',type:'range',value:0,min:0,max:63,step:1},
  ],configuration=>{
    if(result)present(host,result,operation,configuration.step);
    else {host.replaceChildren();note(host,'Press Evaluate explicitly to use the bounded localhost canonical reference. No demonstration runs automatically when building or opening this page.');}
  });
  let pending=false;
  const evaluate=button(fields,'Evaluate explicitly using the local reference',async()=>{
    if(pending)return;
    pending=true;evaluate.disabled=true;host.replaceChildren();note(host,'Evaluating the explicit tiny example locally…');
    const selection=controller.values();
    const query=new URLSearchParams({operation,optimizer:selection.optimizer,rate:String(selection.rate)});
    if(operation==='landscape'){query.set('depth',String(selection.depth));query.set('width',String(selection.width));}
    try{
      result=await previewQuery(query);controller.refresh();
      note(host,'Displayed results retain the settings printed in their record. Changing a control does not silently retune this captured run; evaluate again to use new settings.');
    }catch(error){result=undefined;host.replaceChildren();note(host,error.message+'. No cached or invented numeric fallback was used.');}
    finally{pending=false;evaluate.disabled=false;}
  });
}
