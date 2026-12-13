import assert from "node:assert/strict";
import {writeFileSync} from "node:fs";

// Exercise the actual form and compare measurements returned by the two live Rust sessions.
export async function checkOptions({evaluate,page,wait,id,step}) {
  const controls={size:16,width:64,expansion:64,depth:1,shape:"custom",bias:false,
    rmsEpsilon:.00001,rate:.01,beta1:.8,beta2:.99,epsilon:.000001,scale:2,batch:31,
    channels:3,dtype:"fp32",initSeed:"18446744073709551615",sampleSeed:7};
  async function applyConfig(cfg) {
    await evaluate(`for(const [key,value] of Object.entries(${JSON.stringify(cfg)})) {
      const field=document.getElementById(key);
      if(field.type==="checkbox") field.checked=value;else field.value=value;
    } document.getElementById("apply").click()`);
    await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 0 batches')","custom model");
  }
  async function sample(optimizer,decay,changes={}) {
    const cfg={...controls,optimizer,decay,...changes};
    await applyConfig(cfg);
    const before=await evaluate(id("waves-score")+".textContent");
    const info=await evaluate(id("model-info")+".textContent");
    await evaluate(id("count")+".value=7; "+id("run-count")+".click()");
    await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 7 batches')","seven custom steps");
    return {before,info,after:await evaluate(id("waves-score")+".textContent")};
  }

  // Live TensorPack parameter-count verification across small, wide, deep, and custom (with and without output bias).
  const shapeCases=[
    {shape:"small",width:16,expansion:16,depth:2},
    {shape:"wide",width:32,expansion:65,depth:1},
    {shape:"deep",width:32,expansion:16,depth:4},
    {shape:"standard",width:32,expansion:85,depth:4},
    {shape:"custom",width:24,expansion:40,depth:2},
  ];
  for(const spec of shapeCases) {
    for(const bias of [true,false]) {
      await applyConfig({...controls,optimizer:"adamw32",decay:0,...spec,bias});
      const observed=await evaluate(`(() => {
        const d = document.getElementById("model-info").dataset;
        return {
          plain: Number(d.plainParams),
          waves: Number(d.wavesParams),
          snapPlain: Number(d.snapshotPlainParams),
          snapWaves: Number(d.snapshotWavesParams),
          rows: document.getElementById("size-rows").textContent,
        };
      })()`);
      assert.equal(observed.plain,observed.snapPlain,"plain TensorPack mismatch for "+spec.shape+" bias="+bias);
      assert.equal(observed.waves,observed.snapWaves,"waves TensorPack mismatch for "+spec.shape+" bias="+bias);
      assert.match(observed.rows,new RegExp((observed.plain*4).toLocaleString("en-US")+" B"));
      assert.match(observed.rows,new RegExp((observed.waves*4).toLocaleString("en-US")+" B"));
    }
  }

  const full=await sample("adamw32",0);
  const quant=await sample("hybrid_blockwise_adamw8bit",0);
  if(process.env.PHOTO_SETTINGS_SCREENSHOT) {
    await page("Emulation.setEmulatedMedia",{features:[{name:"prefers-color-scheme",value:"light"}]});
    await page("Emulation.setDeviceMetricsOverride",{width:1280,height:1100,deviceScaleFactor:1,mobile:false});
    await evaluate("const panel=document.querySelector('details');panel.open=true;panel.scrollIntoView()");
    const {data}=await page("Page.captureScreenshot",{format:"png",captureBeyondViewport:false});
    writeFileSync(process.env.PHOTO_SETTINGS_SCREENSHOT,Buffer.from(data,"base64"));
    await evaluate("document.querySelector('details').open=false");
  }
  const decay=await sample("adamw32",.8);
  assert.match(quant.info,/Matrices using 8-bit moment state: 3 plain; 3 waves/);
  assert.equal(full.before,quant.before);
  assert.equal(full.before,decay.before);
  assert.notEqual(full.after,quant.after,"eligible hybrid optimizer must change trained prediction");
  assert.notEqual(full.after,decay.after,"weight decay must change trained prediction");
  const different=await sample("adamw32",0,{initSeed:"123"});
  const shuffled=await sample("adamw32",0,{sampleSeed:17});
  assert.notEqual(different.before,full.before);
  assert.equal(shuffled.before,full.before);
  assert.notEqual(shuffled.after,full.after);
  const replay=await sample("adamw32",0);
  assert.deepEqual(replay,full);
  const bf16=await sample("adamw32",0,{dtype:"bf16"});
  assert.notEqual(bf16.before,bf16.after,"BF16 predictions decode and change after training");
  const noWaves=await sample("adamw32",0,{scale:8});
  assert.match(noWaves.info,/Waves has no extra features/);
  assert.equal(noWaves.after,await evaluate(id("plain-score")+".textContent"));
  await evaluate(id("beta1")+".value=0.999999999; "+id("apply")+".click()");
  assert.match(await evaluate(id("settings-error")+".textContent"),/beta1/);
  assert.equal(await evaluate(id("waves-score")+".textContent"),noWaves.after);
  await evaluate(id("defaults")+".click(); "+id("apply")+".click()");
  await wait("!"+step+".disabled && "+id("status")+".textContent.startsWith('Completed 0 batches')","restore presets");
  return {adamw32:full.after,hybrid:quant.after,decay:decay.after};
}
