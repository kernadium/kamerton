// The ordinary train command is the oracle for the independently retained browser session.
import assert from "node:assert/strict";
import { EngineClient, binary32Tensor, decodeEnvelope, nextRoles } from "../browser/client.mjs";

export async function checkBatches(transport, engine, dtype) {
  const c = new EngineClient(await transport.fork(), engine, dtype);
  await c.initialize();
  const b = binary32Tensor("input", [-0.75, 1, 0, 0.125]);
  const t = binary32Tensor("target", [0.5, -0.25, 0.625, -0.75]);
  const initial = c.initialTrainingInputs().filter(([k]) => !["input", "target"].includes(k));
  const sequence = [[c.input, c.target], [b, t], [c.input, c.target]];
  async function compare(n) {
    const pairs = sequence.slice(0, n).flatMap(([x, y], i) => {
      const prefix = "step_" + String(i).padStart(8, "0");
      return [[prefix + "_input", x], [prefix + "_target", y]];
    });
    const expected = await c.invoke("train", c.configuration(true, true), [...initial, ...pairs], nextRoles);
    const snapshot = c.snapshot();
    for (const role of nextRoles) assert.deepEqual(snapshot.get(role.slice(5)), expected.get(role), role);
    assert.equal(c.completedSteps, n);
  }
  await c.train(1);
  const wrongType = t.slice();
  wrongType[34] = 7; // unsigned32: same payload extent and checksum, not binary32.
  for (const [bad, reason] of [
    [binary32Tensor("target", [0, 1], 1, 2), /engine exit 2: .*shape/],
    [binary32Tensor("target", [0, NaN, 0, 0]), /engine exit 3: .*nonfinite/],
    [b, /engine exit 2: .*name/], [wrongType, /engine exit 2: .*dtype/],
    [t.slice(1), /engine exit 4:/],
  ]) {
    await assert.rejects(c.trainBatch(b, bad), reason);
    await compare(1);
  }
  const cfg = c.configuration(true, true);
  const roles = [["input", b], ["target", t]];
  for (const [configuration, supplied] of [
    [cfg, [...roles, ["parameters", c.state.get("parameters")]]],
    [cfg, roles.slice(0, 1)],
    [{ ...cfg, workload_configuration: { ...cfg.workload_configuration, batch_size: 1 } }, roles],
  ]) {
    const request = await c.envelope("train-step", configuration, supplied, []);
    assert.throws(() => decodeEnvelope(c.transport.stepBatch(request)), /engine exit 2: fresh batch requires/);
    await compare(1);
  }
  assert(Number.isFinite(await c.trainBatch(b, t)));
  await compare(2);
  await assert.rejects(c.save(), /sample history/);
  await c.train(1);
  await compare(3);
}
