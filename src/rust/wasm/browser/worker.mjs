import { EngineClient, createTransport } from "./client.mjs";

let client;
let running = false;
let stopped = false;

self.onmessage = async ({ data }) => {
  if (data.action === "pause") { stopped = true; return; }
  if (running) { postMessage({ kind: "error", message: "pause training before changing the session" }); return; }
  running = true;
  try {
    if (data.action === "initialize") {
      const response = await fetch(`./kamerton-${data.engine}.wasm`);
      if (!response.ok) throw new Error(`module load failed: ${response.status}`);
      client = new EngineClient(await createTransport(await response.arrayBuffer()), data.engine);
      const loss = await client.initialize();
      postMessage({ kind: "ready", loss, steps: 0, lanes: client.transport.lanes, engine: client.engine });
    } else if (!client) {
      throw new Error("initialize a session first");
    } else if (data.action === "save") {
      postMessage({ kind: "saved", session: await client.save() });
    } else if (data.action === "load") {
      const loss = await client.load(data.session);
      postMessage({ kind: "loaded", loss, steps: client.completedSteps });
    } else if (data.action === "train") {
      if (!Number.isSafeInteger(data.steps) || data.steps < 1 || data.steps > 10000) throw new Error("choose 1..10000 steps");
      running = true; stopped = false;
      let remaining = data.steps;
      while (remaining > 0 && !stopped) {
        const chunk = Math.min(remaining, 8);
        const loss = await client.train(chunk);
        remaining -= chunk;
        postMessage({ kind: "progress", loss, steps: client.completedSteps });
        await new Promise(resolve => setTimeout(resolve, 0));
      }
      postMessage({ kind: "finished", steps: client.completedSteps });
    } else {
      throw new Error("unknown session action");
    }
  } catch (error) {
    postMessage({ kind: "error", message: error.message, steps: client?.completedSteps });
  } finally { running = false; }
};
