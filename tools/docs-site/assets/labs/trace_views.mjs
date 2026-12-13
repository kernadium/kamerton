import {controls, output, table, note, plot, button, element} from './controls.mjs';
import {mountExploration} from './exploration_views.mjs';
import {mountMuon} from './muon_views.mjs';

const variants = ['adamw32','hybrid_blockwise_adamw8bit','muon_hybrid32','muon_hybrid_blockwise8bit'];

function selectRun(reference, configuration) {
  const run = reference.graph_runs.find(candidate => candidate.mode === configuration.mode && candidate.optimizer === configuration.optimizer && candidate.learning_rate === Number(configuration.rate) && candidate.batch_size === Number(configuration.batch));
  if (!run) throw new Error('No generated current-reference example matches this exact selection');
  return run;
}

function framesFor(stage, run) {
  const inference = stage.dataset.lab === 'explainer-inference';
  const block = stage.dataset.lab === 'nn-block';
  return run.frames.filter(frame => (!inference || frame.phase === 'forward') && (!block || frame.site.startsWith('blocks.')));
}

export function frameNarration(frame, presentation = 'simple') {
  const shape = frame.shape.length ? frame.shape.join(' by ') : 'scalar';
  if (presentation === 'simple') return `This is the ${frame.site.replaceAll('.', ' ')} store in the ${frame.phase} pass: ${frame.numeric_mode} numbers with shape ${shape}. Stored values have already been rounded as required; values before that rounding use binary64 (64-bit floating-point). These are captured reference values, not animation estimates.`;
  if (presentation === 'technical') return `${frame.phase}/${frame.site}; declared ${frame.numeric_mode} store, shape ${shape}. The stored tensor includes the required store rounding; its pre-round tensor uses canonical binary64. These are captured reference values, not animation estimates.`;
  throw new Error('Unknown explanation presentation');
}

function showFrame(stage, run, configuration) {
  const host = output(stage);host.replaceChildren();
  const frames = framesFor(stage, run);
  const ordinal = Math.max(0,Math.min(frames.length - 1,Number(configuration.frame)));
  const frame = frames[ordinal];
  const slider = stage.querySelector('[name="frame"]');slider.max = String(frames.length - 1);slider.value = String(ordinal);
  table(host,['Captured property','Actual reference value'],[
    ['Store',`${ordinal + 1}/${frames.length}: ${frame.phase} · ${frame.site}`],['Storage mode',frame.numeric_mode],
    ['Shape',frame.shape.length ? frame.shape.join(' × ') : 'scalar'],
    ['Stored values',JSON.stringify(frame.stored)],['Binary64 value before this store',JSON.stringify(frame.pre_round)],
  ]);
  const narration = frameNarration(frame, configuration.level);
  const caption = element('p',narration,'lab-narration');caption.dataset.narration = '';host.append(caption);
  if (stage.dataset.lab !== 'explainer-inference') {
    const step = Math.max(0,Math.min(run.history.length - 1,Number(configuration.step)));
    const observed = run.history[step];
    table(host,['Optimizer observation','Value'],[['Variant',run.optimizer],['Learning rate',run.learning_rate],['Fictional batch rows',run.batch_size],['Loss before selected update',observed.loss],['Prediction before update',JSON.stringify(observed.prediction)]]);
    if (stage.dataset.lab === 'nn-adamw' || stage.dataset.lab === 'op-walk') {
      table(host,['Actual state after this update','Storage','Values'],Object.entries(observed.optimizer_state_after).map(([name,record])=>[name,record.dtype,JSON.stringify(record.values)]));
    }
    plot(host,[run.history.map(entry=>entry.loss)],['Actual reference loss before each of eight updates']);
  }
  note(host,'Fictional regression scores are not probabilities. The tiny reference trace is not a learning passmark, engine execution, hardware qualification, tuned comparison or benchmark ranking.');
  note(host,'Playback visits captured stores only. Reset and seeking select the same recorded frame; no interpolated numeric values are presented.');
}

function speakCurrent(stage) {
  const text = stage.querySelector('[data-narration]')?.textContent;
  const voice = globalThis.speechSynthesis?.getVoices().find(candidate=>candidate.localService);
  if (!voice || !text) {note(output(stage),'No offline voice is available in this browser. The full narration text remains visible.');return;}
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);utterance.voice = voice;
  speechSynthesis.speak(utterance);
}

function familyPlot(stage, reference, configuration) {
  const host = output(stage);host.replaceChildren();
  const runs = variants.map(optimizer=>selectRun(reference,{...configuration,optimizer}));
  plot(host,runs.map(run=>run.history.map(entry=>entry.loss)),variants);
  table(host,['Explicit variant','Initial loss','Loss before eighth update'],runs.map(run=>[run.optimizer,run.history[0].loss,run.history.at(-1).loss]));
  note(host,'These are the same fictional examples, initial weights, eight steps and stated learning rate. They are not tuned, do not choose a best optimizer and provide no speed or learning-quality ranking.');
}

export function mountTrace(stage, reference) {
  const family = stage.dataset.lab === 'op-family';
  const inference = stage.dataset.lab === 'explainer-inference';
  const definitions = [
    {name:'mode',label:'Captured storage mode',options:['fp32','bf16'],value:'fp32'},
    {name:'optimizer',label:'Explicit optimizer',options:variants,value:'adamw32'},
    {name:'rate',label:'Generated learning rate',options:['0.01','0.03'],value:'0.01'},
    {name:'batch',label:'Fictional batch rows',options:[{value:'1',label:'First evening only'},{value:'2',label:'Both evenings'}],value:'2'},
    {name:'level',label:'Explanation',options:[{value:'simple',label:'Simple explanation'},{value:'technical',label:'Technical explanation'}],value:'simple'},
    {name:'frame',label:'Captured store / seek',type:'range',value:0,min:0,max:31,step:1},
    {name:'step',label:'Optimizer update',type:'range',value:0,min:0,max:7,step:1},
  ].filter(definition => !(family && ['optimizer','level','frame','step'].includes(definition.name)) && !(inference && ['step'].includes(definition.name)));
  const controller = controls(stage,definitions, values => {
    const configuration={optimizer:'adamw32',level:'simple',frame:0,step:0,...values};
    if(family)familyPlot(stage,reference,configuration);
    else showFrame(stage,selectRun(reference,configuration),configuration);
  });
  if(family)return;
  const host = stage.querySelector('[data-lab-controls]');
  let timer;
  const stop = () => {clearInterval(timer);timer=undefined;};
  const seek = delta => {const field=controller.fields.frame;field.value=String(Math.max(0,Math.min(Number(field.max),Number(field.value)+delta)));controller.refresh();};
  button(host,'First',()=>{stop();controller.fields.frame.value='0';controller.refresh();});
  button(host,'Previous',()=>{stop();seek(-1);});
  button(host,'Next',()=>{stop();seek(1);});
  const play = button(host,'Play captured stores',()=>{
    stop();timer=setInterval(()=>{if(Number(controller.fields.frame.value)>=Number(controller.fields.frame.max))stop();else seek(1);},700);
  });
  if(matchMedia('(prefers-reduced-motion: reduce)').matches){play.disabled=true;play.textContent='Playback disabled by reduced-motion preference';}
  button(host,'Pause',stop);button(host,'Read current text offline',()=>speakCurrent(stage));
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  if(stage.dataset.lab==='op-walk')mountExploration(stage,'landscape');
  if(stage.dataset.lab==='explainer-training')mountExploration(stage,'learning-map');
  if(stage.dataset.lab==='nn-adamw')mountMuon(stage,reference);
}
