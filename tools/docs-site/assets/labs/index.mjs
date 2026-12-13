import {mountNumbers} from './format_views.mjs';
import {mountTrace} from './trace_views.mjs';
import {mountHardware} from './hardware_views.mjs';
import {mountRandom} from './random_views.mjs';
import {mountTolerance} from './tolerance_views.mjs';
import {mountMeasurement} from './measurement_views.mjs';
import {mountInventory} from './inventory_views.mjs';
import {element,output} from './controls.mjs';

function load(data, name, schema) {
  const record=data[name];
  if(!record)throw new Error('Declared educational data is not bundled with this page');
  if(schema&&record.schema!==schema)throw new Error('Educational data schema differs');
  return record;
}

export function mountLabs(data) {
  let reference, declarations, search;
  for(const stage of document.querySelectorAll('[data-lab]')){
    try{
      switch(stage.dataset.family){
        case 'number':mountNumbers(stage);break;
        case 'hardware':mountHardware(stage);break;
        case 'tolerance':mountTolerance(stage);break;
        case 'measurement':mountMeasurement(stage);break;
        case 'trace':case 'random':
          reference??=load(data,'reference-examples.json','kamerton.docs-reference-examples/v1');
          (stage.dataset.family==='trace'?mountTrace:mountRandom)(stage,reference);break;
        case 'inventory':
          declarations??=load(data,'declarations.json','kamerton.docs-declarations/v1');
          search??=load(data,'search');
          mountInventory(stage,declarations,search);break;
        default:throw new Error('Unknown educational lab family');
      }
    }catch(error){stage.dataset.status='error';output(stage).replaceChildren(element('p','This interaction is unavailable: '+error.message,'lab-error'));}
  }
}
