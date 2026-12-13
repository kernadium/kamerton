// Inspect the exact selected bytes. Neither supplied artifact is executed.
import {createRequire} from "node:module";

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const bytes = Buffer.concat(chunks);

function checkClient(bytes) {
  // Acorn ships with the Node executable. Parse the browser client's direct exports;
  // importing the client here would let top-level browser code run on the build host.
  const {parse} = createRequire(import.meta.url)("internal/deps/acorn/acorn/dist/acorn");
  const program = parse(new TextDecoder("utf-8", {fatal:true}).decode(bytes), {
    ecmaVersion:"latest", sourceType:"module",
  });
  const definitions = new Map();
  for (const statement of program.body) {
    if (statement.type === "ImportDeclaration" || statement.source) {
      throw Error("photo client must be a standalone browser module");
    }
    if (statement.type === "ExportNamedDeclaration" && statement.declaration?.id) {
      definitions.set(statement.declaration.id.name, statement.declaration);
    }
  }
  for (const name of ["binary32Tensor", "createTransport"]) {
    if (definitions.get(name)?.type !== "FunctionDeclaration") throw Error("photo client must export function "+name);
  }
  const client = definitions.get("EngineClient");
  if (client?.type !== "ClassDeclaration") throw Error("photo client must export class EngineClient");
  if (!client.body.body.some(member => member.type === "MethodDefinition" && member.kind === "method" &&
      !member.static && !member.computed && member.key.type === "Identifier" && member.key.name === "trainBatch")) {
    throw Error("photo client EngineClient must declare the instance method trainBatch");
  }
}

if (process.argv[2] === "client.mjs") checkClient(bytes);
else if (process.argv[2] === "engine.wasm") {
  const module = await WebAssembly.compile(bytes);
  const declared = WebAssembly.Module.exports(module);
  if (!declared.some(entry => entry.name === "kamerton_session_step_batch" && entry.kind === "function")) {
    throw new Error("photo engine module does not export fresh-batch training");
  }
  if (WebAssembly.Module.imports(module).length !== 0) throw new Error("photo engine module requires host imports");
} else {
  throw Error("select client.mjs or engine.wasm for the photo staging check");
}
