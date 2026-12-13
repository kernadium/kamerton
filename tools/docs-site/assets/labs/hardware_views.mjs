import {controls,output,table,note,plot} from './controls.mjs';
import {waveGeometry,matrixVectorRoofline,pipelineSchedule} from './model.mjs';

export function mountHardware(stage) {
  controls(stage,[
    {name:'work',label:'Hypothetical work items',value:257,min:1,max:1000000},
    {name:'group',label:'Assumed lanes per group',value:256,min:1,max:1024},
    {name:'resident',label:'Assumed concurrent groups',value:4,min:1,max:128},
    {name:'rows',label:'Matrix rows',value:17,min:1,max:4096},
    {name:'columns',label:'Matrix columns',value:33,min:1,max:4096},
    {name:'tile',label:'Assumed square tile edge',value:16,min:1,max:128},
    {name:'bandwidth',label:'Assumed bandwidth, GB/s (blank = unknown)',value:'',min:0,step:'any'},
    {name:'compute',label:'Assumed compute, TFLOP/s (blank = unknown)',value:'',min:0,step:'any'},
    {name:'latency',label:'Toy dependency latency slots',value:4,min:1,max:16},
    {name:'chains',label:'Toy independent chains',value:1,min:1,max:8},
  ],configuration=>{
    const host=output(stage);host.replaceChildren();
    const geometry=waveGeometry(configuration.work,configuration.group,configuration.resident);
    table(host,['Hypothetical geometry','Calculated count'],[
      ['Groups',geometry.groups],['Waves',geometry.waves],['Allocated lane slots',geometry.allocatedLanes],
      ['Useful lane fraction',geometry.usefulLaneFraction],['Last-wave groups',geometry.lastWaveGroups],
      ['Last-wave fill fraction',geometry.finalWaveFill]]);
    if(stage.dataset.lab==='gpu-matrix'){
      if(![configuration.rows,configuration.columns,configuration.tile].every(value=>Number.isSafeInteger(value)&&value>0))throw new Error('Positive whole matrix dimensions required');
      const tiles=Math.ceil(configuration.rows/configuration.tile)*Math.ceil(configuration.columns/configuration.tile);
      table(host,['Matrix illustration','Count'],[['Real output elements',configuration.rows*configuration.columns],['Square tiles',tiles],['Allocated output slots',tiles*configuration.tile**2],['Boundary padding slots',tiles*configuration.tile**2-configuration.rows*configuration.columns]]);
    }
    if(stage.dataset.lab==='gpu-stall'){
      const schedule=pipelineSchedule(16,configuration.latency,configuration.chains);
      plot(host,[schedule.schedule.map(slot=>slot.chain<0?0:slot.chain+1)],['Toy single-issue schedule; zero denotes an empty issue slot']);
      table(host,['Toy dependency schedule','Slots'],[['Empty issue slots',schedule.emptyIssueSlots],['All tasks complete by slot',schedule.completionSlot]]);
      note(host,'This is a deliberately simple one-issue-port dependency model, not a GPU pipeline, throughput measurement or identified engine bottleneck.');
    }
    const projection=matrixVectorRoofline(configuration.rows,configuration.columns,4,
      (configuration.bandwidth??0)*1e9,(configuration.compute??0)*1e12);
    table(host,['FP32 matrix-vector roofline disclosure','Value'],Object.entries(projection));
    note(host,'Models one FP32 matrix-vector multiply (y = A x): work = 2*rows*columns FLOPs, minimum traffic = 4*(rows*columns + rows + columns) bytes (reading matrix A and vector x, writing vector y).');
    note(host,'No device was queried. Work/group/tile/latency values are hypothetical assumptions. Entering a bandwidth or compute rate does not authenticate it as a hardware measurement.');
    note(host,'Blank hardware values remain not_measured. Roofline bounds are projections from explicit user inputs, not benchmark results, sustained speed, peak-memory proof or device qualification.');
  });
}
