// Shared headless Chromium (CDP) and static file server helpers for docs-site browser checks.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

export const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.css': 'text/css',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.json': 'application/json',
  '.txt': 'text/plain',
  '.mp3': 'audio/mpeg',
};

export const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

export async function startStaticServer(root, { onRequest = null } = {}) {
  const baseDir = path.resolve(root);
  const server = http.createServer((request, response) => {
    onRequest?.(request.method, request.url);
    const file = path.normalize(path.join(baseDir, decodeURIComponent(new URL(request.url, 'http://local').pathname)));
    if (!file.startsWith(baseDir) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      response.writeHead(404);
      response.end();
      return;
    }
    response.writeHead(200, { 'content-type': MIME_TYPES[path.extname(file)] || 'application/octet-stream' });
    response.end(fs.readFileSync(file));
  });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  return {
    server,
    base: `http://127.0.0.1:${server.address().port}/`,
    close: () => server.close(),
  };
}

export async function launchBrowser({ prefix = 'docs-browser-', extraArgs = [] } = {}) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  const browser = spawn(process.env.CHROMIUM || 'chromium-browser', [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
    '--disable-background-networking', '--disable-component-update', '--disable-sync', '--metrics-recording-only',
    '--mute-audio', ...extraArgs, `--user-data-dir=${profile}`, '--remote-debugging-port=0', 'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'] });

  const endpoint = await new Promise((resolve, reject) => {
    let text = '';
    const timer = setTimeout(() => reject(new Error(`the browser did not start: ${text.slice(-300)}`)), 30000);
    browser.stderr.on('data', (chunk) => {
      text += chunk;
      const found = text.match(/DevTools listening on (ws:\/\/\S+)/);
      if (found) { clearTimeout(timer); resolve(found[1]); }
    });
    browser.once('error', (error) => { clearTimeout(timer); reject(error); });
  });

  const socket = new WebSocket(endpoint);
  await new Promise((done, fail) => { socket.onopen = done; socket.onerror = fail; });
  let sequence = 0;
  const pending = new Map();
  const events = [];
  socket.onmessage = (message) => {
    const data = JSON.parse(message.data);
    if (data.id && pending.has(data.id)) {
      const { resolve, reject } = pending.get(data.id);
      pending.delete(data.id);
      if (data.error) reject(new Error(data.error.message)); else resolve(data.result);
    } else events.push(data);
  };

  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
  });

  async function openTab({ log = false } = {}) {
    const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
    const page = (method, params = {}) => send(method, params, sessionId);
    await page('Page.enable');
    await page('Runtime.enable');
    if (log) await page('Log.enable');

    const evaluate = async (expression, { throwOnException = false } = {}) => {
      const result = await page('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (throwOnException && result.exceptionDetails) {
        throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
      }
      return result.result.value;
    };
    const waitLoaded = async ({ pollMs = 50, settleMs = 0 } = {}) => {
      for (let i = 0; i < 100 && !(await evaluate('document.readyState === "complete"').catch(() => false)); i += 1) {
        await sleep(pollMs);
      }
      if (settleMs > 0) await sleep(settleMs);
    };
    const navigate = async (url, opts = {}) => {
      const mark = events.length;
      await page('Page.navigate', { url });
      await waitLoaded(opts);
      return mark;
    };
    const moveMouse = (x, y) => page('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, pointerType: 'mouse' });
    const clickAt = async (x, y) => {
      await moveMouse(x, y);
      await page('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1, pointerType: 'mouse' });
      await page('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1, pointerType: 'mouse' });
    };
    const key = (type, init) => page('Input.dispatchKeyEvent', { type, ...init });
    const errorsSince = (start) => events.slice(start).filter((event) => event.sessionId === sessionId && (
      event.method === 'Runtime.exceptionThrown'
      || (event.method === 'Runtime.consoleAPICalled' && event.params.type === 'error')
      || (event.method === 'Log.entryAdded' && event.params.entry.level === 'error')
    )).map((event) => event.params.exceptionDetails?.exception?.description
      || event.params.entry?.text
      || event.params.args?.map((arg) => arg.value || arg.description).join(' '));
    const close = () => send('Target.closeTarget', { targetId });

    return { targetId, sessionId, page, evaluate, waitLoaded, navigate, moveMouse, clickAt, key, errorsSince, close };
  }

  async function close() {
    await send('Browser.close').catch(() => {});
    browser.kill('SIGKILL');
    socket.close();
    fs.rmSync(profile, { recursive: true, force: true });
  }

  return { send, openTab, close };
}
