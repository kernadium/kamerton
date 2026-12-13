const element = name => document.getElementById(name);
const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
let observations = [];
let downloadUrl;
let hasSession = false;

function status(message, state) {
  element("status").textContent = message;
  element("status").dataset.state = state;
}

function controls(ready, running = false) {
  for (const name of ["train", "save", "load"]) element(name).disabled = !ready || running;
  element("initialize").disabled = running;
  element("engine").disabled = running;
  element("pause").disabled = !running;
}

function observe(steps, loss) {
  element("completed").textContent = String(steps);
  element("loss").textContent = loss.toPrecision(6);
  observations.push([steps, loss]);
  const maximumStep = Math.max(1, ...observations.map(([step]) => step));
  const maximumLoss = Math.max(Number.EPSILON, ...observations.map(([, value]) => value));
  element("curve").setAttribute("points", observations.map(([step, value]) => `${10 + 780 * step / maximumStep},${190 - 180 * value / maximumLoss}`).join(" "));
}

worker.onmessage = ({ data }) => {
  if (["ready", "loaded", "progress"].includes(data.kind)) observe(data.steps, data.loss);
  if (data.kind === "ready") {
    hasSession = true;
    controls(true);
    element("route").textContent = `${data.engine} · ${data.lanes} physical FP32 output lane${data.lanes === 1 ? " (scalar)" : "s"} · BF16 graph stores · AdamW32`;
    status("Ready. Training runs in the worker; this page remains interactive.", "ready");
  } else if (data.kind === "progress") {
    status(`Training · ${data.steps} completed steps`, "training");
  } else if (data.kind === "finished") {
    controls(true); status(`Stopped at ${data.steps} completed steps.`, "ready");
  } else if (data.kind === "saved") {
    element("session").value = data.session;
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    downloadUrl = URL.createObjectURL(new Blob([data.session], { type: "application/json" }));
    element("download").href = downloadUrl; element("download").hidden = false;
    status("Session saved. Download it or copy the bytes below.", "saved");
  } else if (data.kind === "loaded") {
    controls(true); status("Session replayed; all saved artifact digests verified.", "loaded");
  } else if (data.kind === "error") {
    if (Number.isSafeInteger(data.steps)) element("completed").textContent = String(data.steps);
    controls(hasSession); status(data.message, "error");
  }
};
worker.onerror = event => { controls(false); status(event.message, "error"); };
element("initialize").onclick = () => {
  hasSession = false; controls(false); element("initialize").disabled = true; element("engine").disabled = true;
  observations = []; status("Loading WebAssembly…", "loading");
  worker.postMessage({ action: "initialize", engine: element("engine").value });
};
element("train").onclick = () => {
  controls(true, true); status("Training…", "training");
  worker.postMessage({ action: "train", steps: Number(element("steps").value) });
};
element("pause").onclick = () => worker.postMessage({ action: "pause" });
element("save").onclick = () => worker.postMessage({ action: "save" });
element("load").onclick = () => worker.postMessage({ action: "load", session: element("session").value });
element("file").onchange = async () => {
  const file = element("file").files[0];
  if (file) element("session").value = await file.text();
};
