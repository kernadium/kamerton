import {controls,output,table,note,plot} from './controls.mjs';
import {formats,roundFormat,representableSteps} from './numbers.mjs';

export function mountTolerance(stage) {
  controls(stage,[
    {name:'expected',label:'Illustrative reference value',value:1,step:'any'},
    {name:'actual',label:'Illustrative candidate value',value:1.01,step:'any'},
    {name:'absolute',label:'User-selected absolute band (not an engine tolerance)',value:0.02,min:0,step:'any'},
    {name:'format',label:'Stored-value grid',options:Object.keys(formats),value:'bf16'},
  ],configuration=>{
    const host=output(stage);host.replaceChildren();
    if(![configuration.expected,configuration.actual,configuration.absolute].every(Number.isFinite)||configuration.absolute<0)throw new Error('Finite values and a nonnegative illustrative band are required');
    const distance=Math.abs(configuration.actual-configuration.expected);
    const rounded=roundFormat(configuration.actual,formats[configuration.format]);
    table(host,['Educational calculation','Value'],[['Absolute distance',distance],['User-selected band',configuration.absolute],['Inside this illustrative band',distance<=configuration.absolute],['Stored candidate',rounded.value],['Rounding distance',Math.abs(rounded.value-configuration.actual)]]);
    plot(host,[representableSteps(formats[configuration.format],16,configuration.expected)],['Stored positive values near the selected reference magnitude']);
    note(host,'This is an absolute-distance teaching control, not the benchmark tensor judge, a calibrated tolerance, a relative-error rule, a passmark or permission to change any existing numerical limit. No engine result is accepted here.');
  });
}
