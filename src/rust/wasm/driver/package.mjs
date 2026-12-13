// Assemble browser assets from already-built modules; never download or rebuild anything.
import { copyFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const [engine, module] = process.argv.slice(2);
if (!["educational", "optimized"].includes(engine) || !module) throw new Error("usage: package.mjs educational|optimized <module.wasm>");
const output = "build/browser";
mkdirSync(output, { recursive: true });
for (const name of ["index.html", "client.mjs", "page.mjs", "worker.mjs"]) {
  copyFileSync(fileURLToPath(new URL(`../browser/${name}`, import.meta.url)), join(output, name));
}
copyFileSync(module, join(output, `kamerton-${engine}.wasm`));
console.log(`Browser assets assembled in ${output}; module: ${engine}`);
