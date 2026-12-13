import assert from "node:assert/strict";
import {writeFileSync} from "node:fs";
import {checkOptions} from "./photo-options-check.mjs";

export async function checkPhoto({evaluate,page,sleep,live,requests,errors}) {
  const wait=async (expression,description,attempts=200)=>{
    for(let i=0;i<attempts;i++){if(await evaluate(expression)) return;await sleep(100);}
    throw Error(description+": "+await evaluate("document.getElementById('availability').textContent+' '+document.getElementById('status').textContent"));
  };
  const id=k=>"document.getElementById("+JSON.stringify(k)+")";
  if(!live) {
    assert.equal(await evaluate(id("static")+".hidden"),false);
    assert.equal(await evaluate("[...document.querySelectorAll('#static img')].every(i=>i.complete && i.naturalWidth===96)"),true);
    return;
  }
  const step="document.querySelector('[data-count=\"1\"]')";
  const imageDigests=()=>evaluate(`Promise.all(["plain","waves"].map(async id=>{
    const canvas=document.getElementById(id);
    const rgba=canvas.getContext("2d").getImageData(0,0,canvas.width,canvas.height).data;
    return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",rgba)));
  }))`);
  await wait("!"+step+".disabled && !"+id("experiment")+".hidden","live initialization");
  const baseline=await evaluate(id("waves-score")+".textContent");
  // Choosing an example is inert until the button is pressed. Run the offline
  // path through the real UI and restore the starter before comparing scores.
  await evaluate(id("picture-choice")+".value='rings'");
  assert.equal(await evaluate(id("waves-score")+".textContent"),baseline);
  await evaluate(id("starter")+".click()");
  await wait("!"+step+".disabled && "+id("source-credit")+".textContent.includes('rings repeat')","offline rings");
  await evaluate(id("picture-choice")+".value='starter';"+id("starter")+".click()");
  await wait("!"+step+".disabled && "+id("waves-score")+".textContent==="+JSON.stringify(baseline),"restore starter");
  const readoutText=await evaluate(id("size-rows")+".textContent");
  assert.match(readoutText,/Raw uncompressed RGB/);
  assert.match(readoutText,/27,648 B/);
  assert.match(readoutText,/Browser PNG/);
  assert.match(readoutText,/Closest decoded JPEG to Plain/);
  assert.match(readoutText,/Closest decoded JPEG to Waves/);
  await evaluate(step+".click()");
  await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 1 batch')","fresh pixel batch");
  assert.notEqual(await evaluate(id("waves-score")+".textContent"),baseline);
  const firstPictures=await imageDigests();
  await evaluate(id("reset")+".click()");
  await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 0 batches')","reset");
  assert.equal(await evaluate(id("waves-score")+".textContent"),baseline);
  await evaluate(step+".click()");
  await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 1 batch')","replayed pixel batch");
  assert.deepEqual(await imageDigests(),firstPictures,"both complete RGB pictures replay exactly");
  for(const level of ["simple","expert"]) {
    await evaluate(`document.querySelector('[data-level-choice="${level}"]').click()`);
    assert.equal(await evaluate("document.documentElement.dataset.levelActive"),level);
    for(const scheme of ["light","dark"]) {
      await page("Emulation.setEmulatedMedia",{features:[{name:"prefers-color-scheme",value:scheme}]});
      for(const width of [1440,1024,768,390,360]) {
        await page("Emulation.setDeviceMetricsOverride",{width,height:840,deviceScaleFactor:1,mobile:width<600});
        assert.equal(await evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth"),true,"horizontal overflow at "+width+" ("+scheme+"/"+level+")");
      }
    }
  }
  await evaluate(`document.querySelector('[data-level-choice="simple"]').click()`);
  assert.equal(await evaluate("document.querySelector('[data-count=\"500\"]').click(); "+id("pause")+".click(); "+id("status")+".textContent"),"Pause requested.");
  await wait("!"+step+".disabled","pause");
  assert.equal(await evaluate(id("status")+".textContent.includes('500 batches')"),false);
  const count=requests.length;
  const input=await page("DOM.getDocument");
  const {nodeId}=await page("DOM.querySelector",{nodeId:input.root.nodeId,selector:"#photo"});
  // The test caller supplies no arbitrary filesystem path to the app itself.
  await page("DOM.setFileInputFiles",{nodeId,files:[new URL("../assets/photographic-memory/plain.png",import.meta.url).pathname]});
  await wait("!"+step+".disabled && "+id("waves-score")+".textContent!=="+JSON.stringify(baseline),"local file ready");
  assert.match(await evaluate(id("grid-info")+".textContent"),/Native size: 96 × 96/);
  const sizes=()=>evaluate("['target','plain','waves'].map(name=>document.getElementById(name).width+'x'+document.getElementById(name).height).join(' ')");
  assert.equal(await sizes(),"96x96 96x96 96x96");
  // A photo follows the grid side: about side × side pixels, the same for the target and both networks.
  await evaluate(id("size")+".value=48; "+id("apply")+".click()");
  await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 0 batches')","smaller photo grid");
  assert.equal(await sizes(),"48x48 48x48 48x48");
  assert.equal(await evaluate(id("target-size")+".textContent"),"Trained at 48 × 48 pixels (original 96 × 96)");
  // The edge score and the error map come from the last full picture; switching asks for nothing.
  await evaluate(step+".click()");
  await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 1 batch')","photo step");
  assert.match(await evaluate(id("plain-edges")+".textContent"),/^Edges recovered \d+%$/);
  const shownStatus=await evaluate(id("status")+".textContent"), shown=await evaluate(id("waves")+".toDataURL()");
  await evaluate(id("error-map")+".click()");
  assert.notEqual(await evaluate(id("waves")+".toDataURL()"),shown);
  assert.equal(await evaluate(id("error-legend")+".hidden"),false);
  await evaluate(id("error-map")+".click()");
  assert.equal(await evaluate(id("waves")+".toDataURL()"),shown);
  assert.equal(await evaluate(id("status")+".textContent"),shownStatus);
  await evaluate(id("size")+".value=96; "+id("apply")+".click()");
  await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 0 batches')","photo grid restored");
  assert.equal(await sizes(),"96x96 96x96 96x96");
  const imported=await evaluate(`(async()=>{
    const create=URL.createObjectURL.bind(URL), click=HTMLAnchorElement.prototype.click;
    let blob;
    try {
      URL.createObjectURL=value=>{blob=value;return create(value);};
      HTMLAnchorElement.prototype.click=function(){};
      document.getElementById("save").click();
    } finally {URL.createObjectURL=create;HTMLAnchorElement.prototype.click=click;}
    const transfer=new DataTransfer();
    transfer.items.add(new File([blob],"comparison.json",{type:"application/json"}));
    const input=document.getElementById("compare");
    input.files=transfer.files;await input.onchange({target:input});
    return document.getElementById("saved").textContent;
  })()`);
  assert.match(imported,/Saved: deep/);
  assert.match(imported,/rate 0\.001 · decay 0/);
  const labels=await evaluate("[...document.querySelectorAll('#saved details dt')].map(term=>term.textContent)");
  assert.equal(labels.length,19);
  for(const name of ["Weight decay","Output bias","First-moment beta","Second-moment beta",
    "Parameter seed (unsigned decimal)","Pixel shuffle seed"]) assert.ok(labels.includes(name),name);
  assert.equal(await evaluate("document.querySelector('#saved details').open"),false);
  const after=requests.slice(count);
  assert.ok(after.every(([method,url])=>method==="GET" && /^\/assets\/photographic-memory\/[a-z-]+\.mjs$/.test(url)),"unexpected request during photo read: "+JSON.stringify(after));
  // The shared header keeps the reader's site preferences; the experiment itself stores nothing.
  const sitePreferences=["kamerton-docs-theme","kamerton-docs-level","kamerton-docs-lang","kamerton-docs-engine"];
  const stored=await evaluate("[...Object.keys(localStorage).map(key=>'local:'+key),...Object.keys(sessionStorage).map(key=>'session:'+key)]");
  assert.deepEqual(stored.filter(key=>!sitePreferences.map(name=>"local:"+name).includes(key)),[],"the photo page stored more than the site preferences");
  // The option checks vary the generated grid size. An uploaded picture keeps
  // its native grid, so leave the upload scenario before testing that control.
  await evaluate(id("picture-choice")+".value='starter';"+id("starter")+".click()");
  await wait("!"+step+".disabled && "+id("waves-score")+".textContent==="+JSON.stringify(baseline),"restore generated grid");
  console.log("Actual optimizer comparisons:",await checkOptions({evaluate,page,wait,id,step}));
  assert.deepEqual(errors(),[]);
  if(process.env.PHOTO_SCREENSHOT) {
    await evaluate(id("starter")+".click()");
    await wait("!"+step+".disabled && "+id("waves-score")+".textContent==="+JSON.stringify(baseline),"starter ready");
    await page("Emulation.setEmulatedMedia",{features:[{name:"prefers-color-scheme",value:"light"}]});
    await page("Emulation.setDeviceMetricsOverride",{width:1280,height:900,deviceScaleFactor:1,mobile:false});
    await evaluate("document.querySelector('[data-count=\"500\"]').click()");
    await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 500 batches')","capture trained view",1500);
    const {data}=await page("Page.captureScreenshot",{format:"png",captureBeyondViewport:false});
    writeFileSync(process.env.PHOTO_SCREENSHOT,Buffer.from(data,"base64"));
  }
}
