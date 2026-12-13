#!/usr/bin/env node
// Native diagnostic transport for the same browser-neutral memory client.
import { readFileSync } from "node:fs";
import { createTransport, EngineClient, digest } from "../browser/client.mjs";

const [mode, path, dtype = "bf16"] = process.argv.slice(2);
const engine = process.env.KAMERTON_WASM_ENGINE ?? "educational";
if (!path || !["serve", "wasm"].includes(mode)) {
  throw new Error("usage: run-tiny-case.mjs serve|wasm <module.wasm> [bf16|fp32]");
}
const transport = await createTransport(readFileSync(path));
if (mode === "serve") {
  process.stdout.write(transport.exchange(readFileSync(0)));
} else {
  const client = new EngineClient(transport, engine, dtype);
  const before = await client.initialize();
  const after = await client.train(8);
  console.log(JSON.stringify({ engine, dtype, physical_lanes: transport.lanes, completed_steps: client.completedSteps, initial_loss: before, final_loss: after, session_sha256: await digest(new TextEncoder().encode(await client.save())) }));
}
