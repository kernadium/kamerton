// Real Chromium integration: Web Worker training, main-thread liveness and replayable sessions.
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { createServer } from "node:http";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const arguments_ = process.argv.slice(2);
// These bounds diagnose stalled browser plumbing, not training speed.
const browserGuardMs = 60_000;
const commandGuardMs = 90_000;
const selections = arguments_[0] === "--engine" ? [[arguments_[1], arguments_[2]]] : [["educational", arguments_[0]], ["optimized", arguments_[1]]];
assert(selections.every(([engine, path]) => ["educational", "optimized"].includes(engine) && path), "provide --engine educational|optimized <module>, or two module paths");
const browserRoot = fileURLToPath(new URL("../browser/", import.meta.url));
const files = new Map([
  ...selections.map(([engine, path]) => [`/kamerton-${engine}.wasm`, resolve(path)]),
  ...["index.html", "client.mjs", "worker.mjs", "page.mjs"].map(name => [`/${name}`, join(browserRoot, name)]),
]);
const server = createServer((request, response) => {
  const path = files.get(request.url === "/" ? "/index.html" : request.url);
  if (!path) { response.writeHead(404); response.end(); return; }
  response.setHeader("Content-Type", path.endsWith(".wasm") ? "application/wasm" : path.endsWith(".mjs") ? "text/javascript" : "text/html");
  response.end(readFileSync(path));
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const address = server.address();
// Chromium's local IPC sockets need a short operating-system temporary path. The profile
// stays in the caller's scratch directory; only browser-internal IPC uses its OS default.
const browserEnvironment = { ...process.env };
delete browserEnvironment.TMPDIR;
const browserCandidates = ["chromium-browser", "chromium", "chrome-headless-shell", "google-chrome"];
const qualityGatesPath = fileURLToPath(new URL("../../../../spec/quality-gates.json", import.meta.url));
const chromiumRequirement = JSON.parse(readFileSync(qualityGatesPath, "utf8"))?.frontdoor?.families?.rust?.tool_versions?.["chromium-browser"];
const floorMatch = typeof chromiumRequirement === "string" ? chromiumRequirement.match(/^>=\s*(\d+)$/) : null;
assert(floorMatch, `spec/quality-gates.json must declare rust chromium-browser >=<major>, found ${chromiumRequirement}`);
const minimumBrowserMajor = Number(floorMatch[1]);
// The test serves every page itself from 127.0.0.1. These flags turn off Chromium background
// services (updates, sign-in, crash reporting, metrics upload) and block non-loopback hostname
// resolution; to verify no network access is needed, run the test in a container with --network=none.
const noBackgroundTraffic = ["--disable-background-networking", "--disable-component-update", "--disable-sync", "--metrics-recording-only", "--disable-breakpad", "--disable-crash-reporter", "--disable-client-side-phishing-detection", "--disable-default-apps", "--no-first-run", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1"];
function probeBrowserVersion(executable, environment) {
  const result = spawnSync(executable, ["--version"], { encoding: "utf8", env: environment, timeout: browserGuardMs });
  if (result.error) return { ok: false, reason: result.error.code ?? result.error.message };
  const text = (result.stdout || "").trim() || (result.stderr || "").trim();
  if (result.status !== 0 || text.length === 0) return { ok: false, reason: text || `exit ${result.status}` };
  const match = text.match(/(\d+)\.\d+/);
  const major = match ? Number(match[1]) : 0;
  return { ok: true, version: text, major };
}
function selectBrowserCandidates(environment) {
  const configured = environment.KAMERTON_CHROMIUM_BIN;
  if (configured !== undefined) {
    const trimmed = configured.trim();
    assert(trimmed.length > 0, "KAMERTON_CHROMIUM_BIN is set to an empty path");
    const probed = probeBrowserVersion(trimmed, environment);
    assert(probed.ok, `KAMERTON_CHROMIUM_BIN (${trimmed}) failed --version: ${probed.reason}`);
    assert(
      probed.major >= minimumBrowserMajor,
      `KAMERTON_CHROMIUM_BIN (${trimmed}) version ${probed.version} is below required >=${minimumBrowserMajor} from spec/quality-gates.json`,
    );
    return { candidates: [{ executable: trimmed, version: probed.version }], failures: [] };
  }
  const matching = [];
  const failures = [];
  for (const candidate of browserCandidates) {
    const probed = probeBrowserVersion(candidate, environment);
    if (!probed.ok) { failures.push(`${candidate} (${probed.reason})`); continue; }
    if (probed.major >= minimumBrowserMajor) {
      matching.push({ executable: candidate, version: probed.version });
    } else {
      failures.push(`${candidate} (version ${probed.version} is below >=${minimumBrowserMajor})`);
    }
  }
  return { candidates: matching, failures };
}
async function stopBrowserProcess(child) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return;
  const exited = new Promise(resolve => child.once("exit", resolve));
  child.kill("SIGTERM");
  let timer;
  await Promise.race([exited, new Promise(resolve => { timer = setTimeout(resolve, 5000); })]);
  clearTimeout(timer);
  if (child.exitCode === null && child.signalCode === null) {
    child.kill("SIGKILL");
    await exited;
  }
}
async function launchWorkingBrowser(environment) {
  const { candidates, failures } = selectBrowserCandidates(environment);
  for (const candidate of candidates) {
    const attemptProfile = mkdtempSync(join(tmpdir(), "kamerton-wasm-browser-"));
    const child = spawn(candidate.executable, ["--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", ...noBackgroundTraffic, "--remote-debugging-port=0", `--user-data-dir=${attemptProfile}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"], env: environment });
    try {
      const endpoint = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("Chromium DevTools startup timeout")), browserGuardMs);
        let stderr = "";
        child.stderr.on("data", bytes => {
          stderr += bytes;
          const match = stderr.match(/DevTools listening on (ws:\/\/\S+)/);
          if (match) { clearTimeout(timer); resolve(match[1]); }
        });
        child.once("error", error => { clearTimeout(timer); reject(error); });
        child.once("exit", (code, signal) => { clearTimeout(timer); reject(new Error(`Chromium exited ${code ?? signal} before connection: ${stderr.trim()}`)); });
      });
      return { chromium: child, endpoint, profile: attemptProfile, browserVersion: candidate.version };
    } catch (error) {
      await stopBrowserProcess(child);
      rmSync(attemptProfile, { recursive: true, force: true });
      failures.push(`${candidate.executable} (${error.message})`);
    }
  }
  throw new Error(`No working headless Chromium or Chrome found (${browserCandidates.join(", ")}); set KAMERTON_CHROMIUM_BIN or install a working headless browser. Tried: ${failures.join("; ")}`);
}
let chromium;
let profile;
let connection;
let loadTimer;
try {
  let endpoint;
  let browserVersion;
  ({ chromium, endpoint, profile, browserVersion } = await launchWorkingBrowser(browserEnvironment));
  connection = new WebSocket(endpoint);
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("Chromium DevTools connection timeout")), browserGuardMs);
    connection.onopen = () => { clearTimeout(timer); resolve(); };
    connection.onerror = error => { clearTimeout(timer); reject(error); };
  });
  let nextMessageId = 1;
  let pageLoaded = () => {};
  const pending = new Map();
  connection.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.method === "Page.loadEventFired") pageLoaded();
    const waiter = pending.get(message.id);
    if (!waiter) return;
    pending.delete(message.id);
    clearTimeout(waiter.timer);
    if (message.error) waiter.reject(new Error(JSON.stringify(message.error)));
    else waiter.resolve(message.result);
  };
  function command(method, parameters = {}, sessionId) {
    return new Promise((resolve, reject) => {
      const messageId = nextMessageId++;
      const timer = setTimeout(() => { pending.delete(messageId); reject(new Error(`browser command timeout: ${method}`)); }, commandGuardMs);
      pending.set(messageId, { resolve, reject, timer });
      connection.send(JSON.stringify({ id: messageId, method, params: parameters, ...(sessionId ? { sessionId } : {}) }));
    });
  }
  const target = await command("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await command("Target.attachToTarget", { targetId: target.targetId, flatten: true });
  await command("Page.enable", {}, sessionId);
  const loaded = new Promise((resolve, reject) => {
    pageLoaded = () => { clearTimeout(loadTimer); resolve(); };
    loadTimer = setTimeout(() => reject(new Error("browser page load timeout")), browserGuardMs);
  });
  await Promise.all([loaded, command("Page.navigate", { url: `http://127.0.0.1:${address.port}/` }, sessionId)]);
  async function evaluate(expression) {
    const result = await command("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  }
  async function waitFor(expression) {
    return evaluate(`new Promise((resolve, reject) => {
      const deadline = performance.now() + ${browserGuardMs};
      function inspect() {
        if (${expression}) { resolve(true); return; }
        if (performance.now() > deadline) { reject(new Error('browser condition timeout: ' + document.getElementById('status')?.textContent)); return; }
        setTimeout(inspect, 20);
      }
      inspect();
    })`);
  }
  await waitFor("document.getElementById('initialize') !== null");
  for (const [engine] of selections) {
    // Chromium executes a fresh sample against the same resident owner used by the worker.
    const summary = await evaluate(`(async () => {
      const { createTransport, EngineClient, binary32Tensor } = await import("/client.mjs");
      const transport = await createTransport(await (await fetch("/kamerton-${engine}.wasm")).arrayBuffer());
      const client = new EngineClient(transport, "${engine}", "fp32");
      await client.initialize();
      const loss = await client.trainBatch(binary32Tensor("input", [1, 0, 0, 1]), binary32Tensor("target", [0, 1, 1, 0]));
      return [Number.isFinite(loss), client.completedSteps];
    })()`);
    assert.deepEqual(summary, [true, 1]);
    // Given: the real page creates the chosen module inside its dedicated Web Worker.
    await evaluate(`document.getElementById('engine').value = '${engine}'; document.getElementById('initialize').click()`);
    await waitFor("document.getElementById('status').dataset.state === 'ready'");
    assert.match(await evaluate("document.getElementById('route').textContent"), engine === "optimized" ? /4 physical/ : /1 physical/);
    // When: training runs and the page schedules another main-thread animation frame.
    await evaluate("document.getElementById('steps').value = '10000'; document.getElementById('train').click()");
    await waitFor("Number(document.getElementById('completed').textContent) > 0 && document.getElementById('status').dataset.state === 'training'");
    assert.equal(await evaluate("new Promise(resolve => requestAnimationFrame(() => resolve(document.getElementById('status').dataset.state)))"), "training");
    await evaluate("document.getElementById('pause').click()");
    await waitFor("document.getElementById('status').dataset.state === 'ready'");
    await evaluate("document.getElementById('save').click()");
    await waitFor("document.getElementById('status').dataset.state === 'saved'");
    const checkpoint = await evaluate("document.getElementById('session').value");
    const completed = JSON.parse(checkpoint).completed_steps;
    assert(completed > 0);
    await evaluate("document.getElementById('steps').value = '8'; document.getElementById('train').click()");
    await waitFor(`document.getElementById('status').dataset.state === 'ready' && Number(document.getElementById('completed').textContent) === ${completed + 8}`);
    // Then: loading restores the saved point, and a damaged save is refused without losing it.
    await evaluate("document.getElementById('load').click()");
    await waitFor("document.getElementById('status').dataset.state === 'loaded'");
    assert.equal(await evaluate("Number(document.getElementById('completed').textContent)"), completed);
    await evaluate("{ const saved = JSON.parse(document.getElementById('session').value); saved.state[0].bytes[0] ^= 1; document.getElementById('session').value = JSON.stringify(saved); document.getElementById('load').click(); }");
    await waitFor("document.getElementById('status').dataset.state === 'error'");
    assert.match(await evaluate("document.getElementById('status').textContent"), /digest mismatch/);
    assert.equal(await evaluate("Number(document.getElementById('completed').textContent)"), completed);
    console.log(JSON.stringify({ engine, browser: browserVersion, node: process.version, worker_training: "executed", main_thread_animation: "responsive", save_load: "replayed_and_verified", corrupt_save: "refused", completed_steps: completed }));
  }
} finally {
  clearTimeout(loadTimer);
  connection?.close();
  await stopBrowserProcess(chromium);
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
  // Only this test's freshly allocated browser profile, after its process exits.
  if (profile) rmSync(profile, { recursive: true, force: true });
}
