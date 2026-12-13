import {controls,output,table,note,plot,button,previewQuery} from './controls.mjs';
import {wordsAtAddress,uniformFraction} from './random.mjs';

export function mountRandom(stage, reference) {
  const controller=controls(stage,[
    {name:'seed',label:'Unsigned 64-bit seed',type:'text',value:'0x123'},
    {name:'counter',label:'Unsigned 64-bit counter',type:'text',value:'0'},
    {name:'stream',label:'Unsigned 64-bit stream',type:'text',value:'0'},
  ],configuration=>{
    const host=output(stage);host.replaceChildren();
    const words=wordsAtAddress(configuration.seed,configuration.counter,configuration.stream);
    table(host,['Word','Unsigned uint32','Hexadecimal','full24 fraction'],words.map((word,index)=>[index,word,'0x'+word.toString(16).padStart(8,'0'),uniformFraction(word)]));
    note(host,'Counter = [counter low, counter high, stream low, stream high]; key = [seed low, seed high]. Ten Philox rounds precede full24: (word >>> 8) × 2⁻²⁴. These uniform fractions are not normal starting weights.');
    if(stage.dataset.lab==='spec-init-signal'){
      const run=reference.graph_runs[0];
      table(host,['Frozen example seed','Actual initial weights'],[['0x123',JSON.stringify(run.initial_weights)]]);
      note(host,'The frozen weight example comes from the canonical reference\'s initialization. To evaluate another seed, use the explicit local reference button; changing a Philox address above does not silently relabel these weights.');
    }
    const sequence=Array.from({length:32},(_unused,index)=>wordsAtAddress(configuration.seed,String(index),configuration.stream)).flat().map(uniformFraction);
    plot(host,[sequence],['128 full24 samples at counters 0 through 31 in the selected stream']);
  });
  if(stage.dataset.lab==='spec-init-signal')button(stage.querySelector('[data-lab-controls]'),'Evaluate this seed using the local reference',async()=>{
    const host=output(stage);
    try{
      const record=await previewQuery(new URLSearchParams({operation:'initialization',seed:controller.values().seed}));
      table(host,['Local reference seed','Actual weights'],[[record.seed,JSON.stringify(record.weights)]]);
    }catch(error){note(host,error.message+'. Static examples remain available; no fallback weights were generated.');}
  });
}
