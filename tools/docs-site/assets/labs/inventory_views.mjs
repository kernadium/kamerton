import {controls,output,table,note,element} from './controls.mjs';
import {searchWithMatches} from '../search.mjs';

export function mountInventory(stage, declarations, search) {
  controls(stage,[{name:'query',label:'Filter current engine names, terms or synonyms (e.g. q8 state, quantised moments)',type:'search',value:''}],configuration=>{
    const host=output(stage);host.replaceChildren();
    if(stage.dataset.lab==='eng-glossary'){
      const matches=searchWithMatches(search,configuration.query||'optimizer');
      const list=element('ul','','glossary-lab-results');
      for(const hit of matches){
        const row=element('li');
        const link=element('a',hit.page.title+' — '+hit.page.summary);
        link.href=hit.page.url;
        row.append(link);
        if(hit.matchedAlias){
          row.append(' ',element('span',`Matched synonym: ${hit.matchedAlias}`,'search-synonym-badge'));
        }
        list.append(row);
      }
      if(matches.length)host.append(list);
      else note(host,'No current documentation or glossary entry matches this term.');
      return;
    }
    const engines=declarations.engines.filter(engine=>engine.engine_id.includes(configuration.query.toLowerCase()));
    table(host,['Current engine','Declaration status','Declared routes'],engines.map(engine=>[engine.engine_id,engine.status,JSON.stringify(engine.routes)]));
    if(stage.dataset.lab==='engine-size')note(host,'Code counts are not_measured: no counting-policy-bound source metrics are loaded. There is no unmeasured size ranking or fabricated zero count.');
    else if(stage.dataset.lab==='eng-results')note(host,'Qualified benchmark results are unavailable. There are no timings or rankings to filter, no publishable result is inferred, and an empty inventory is not evidence of equal speed.');
    else note(host,'These routes come from the current checked-in package declarations. Declaration is not runtime availability, hardware identity, execution coverage or qualification.');
  });
}
