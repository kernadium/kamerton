// Integration checks execute each actual module independently, not one engine as another's oracle.
import assert from "node:assert/strict";
import { checkBatches } from "./check-batches.mjs";
import { checkRounding } from "./check-rounding.mjs";
import { readFileSync } from "node:fs";
import { EngineClient, createTransport, encodeEnvelope, decodeEnvelope, nextRoles, trainStepRoles } from "../browser/client.mjs";

const arguments_ = process.argv.slice(2);
const selections = arguments_[0] === "--engine" ? [[arguments_[1], arguments_[2]]] : [["educational", arguments_[0]], ["optimized", arguments_[1]]];
assert(selections.length > 0 && selections.every(([engine, path]) => ["educational", "optimized"].includes(engine) && path), "provide --engine educational|optimized <module>, or two module paths");
for (const [engine, path] of selections) {
  for (const dtype of ["bf16", "fp32"]) {
    // Given: the actual zero-import module, with its own selected engine and precision.
    const transport = await createTransport(readFileSync(path));
    if (engine === "optimized" && dtype === "fp32") await checkRounding(await transport.fork());
    await checkBatches(transport, engine, dtype);
    assert.equal(transport.lanes, engine === "optimized" ? 4 : 1);
    const client = new EngineClient(transport, engine, dtype);
    const initialLoss = await client.initialize();
    assert(Number.isFinite(initialLoss));
    const initialInputs = client.initialTrainingInputs();
    const ordinaryStep = await client.invoke("train-step", client.configuration(true, true), initialInputs, trainStepRoles);
    assert.equal(ordinaryStep.size, trainStepRoles.length);
    const sequenceInputs = initialInputs.filter(([name]) => !["input", "target"].includes(name));
    for (let ordinal = 0; ordinal < 4; ordinal++) {
      const prefix = `step_${String(ordinal).padStart(8, "0")}`;
      sequenceInputs.push([`${prefix}_input`, client.input], [`${prefix}_target`, client.target]);
    }
    const ordinaryTrain = await client.invoke("train", client.configuration(true, true), sequenceInputs, nextRoles);
    assert.equal(ordinaryTrain.size, nextRoles.length);
    assert.notDeepEqual(ordinaryTrain.get("next_parameters"), client.state.get("parameters"));
    const unproven = initialInputs.map(([name, bytes]) => [name, ordinaryTrain.get(`next_${name}`) ?? bytes]);
    await assert.rejects(client.invoke("train-step", client.configuration(true, true), unproven, trainStepRoles), /engine exit 2/);
    // When: one resident chunk trains, its complete state is saved, and training advances again.
    const loss = await client.train(4);
    const checkpoint = await client.save();
    await client.train(4);
    const expected = await client.save();
    const resumed = new EngineClient(await createTransport(readFileSync(path)), engine, dtype);
    assert.equal(await resumed.load(checkpoint), loss);
    await resumed.train(4);
    // Then: restoring the same route reproduces every future state artifact byte exactly.
    assert.equal(await resumed.save(), expected);
    assert.equal(resumed.completedSteps, 8);
    const corrupted = JSON.parse(checkpoint);
    corrupted.state[0].bytes[0] ^= 1;
    await assert.rejects(resumed.load(JSON.stringify(corrupted)), /digest mismatch/);
    assert.equal(await resumed.save(), expected, "failed load must preserve the live session");
    const inconsistent = JSON.parse(checkpoint);
    inconsistent.completed_steps += 1;
    await assert.rejects(resumed.load(JSON.stringify(inconsistent)), /does not match the replayed session/);
    assert.equal(await resumed.save(), expected, "failed replay must preserve the live session");
    await assert.rejects(resumed.train(0), /1\.\.64/);
    const truncated = encodeEnvelope(new TextEncoder().encode("{}"), []).slice(0, -1);
    assert.throws(() => decodeEnvelope(transport.exchange(truncated)), /engine exit 4/);
    const foreign = new EngineClient(await createTransport(readFileSync(path)), engine === "optimized" ? "educational" : "optimized", dtype);
    await assert.rejects(foreign.initialize(), /engine exit 2/);
    console.log(JSON.stringify({ engine, dtype, node: process.version, physical_lanes: transport.lanes, resident_steps: 8, checkpoint_replay: "exact", malformed_envelope: "refused", foreign_engine: "refused" }));
  }
}
