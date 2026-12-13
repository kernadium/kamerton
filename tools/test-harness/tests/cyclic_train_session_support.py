"""Synthetic cyclic train_sequence_control session engine for harness tests, no engine math."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from kamerton_benchmark.jsonio import JsonObject, JsonValue, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    configuration,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.runtime.source_binding import (
    SOURCE_BINDING_ARTIFACT_PATH,
    SOURCE_BINDING_REFERENCE_VARIABLE,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.time_budget.train_sequence_inputs import (
    TRAIN_SEQUENCE_CONTROL_ROLE,
    train_sequence_control,
)
from ordinary_session_test_support import SOURCE_BINDING

_CYCLIC_ENGINE_BODY = """#!{python}
import sys as _cs_sys
if "--session" in _cs_sys.argv:
    def _run_cyclic_session():
        import hashlib, json, os, time
        from pathlib import Path
        from kamerton_benchmark.jsonio import canonical_json_bytes as encode
        from kamerton_benchmark.ordinary.ordinary_session import (
            decode_body,
            encode_frame,
            received_open_request,
        )
        ref = json.loads(os.environ[{source_var!r}])
        src = Path({source_art!r}).read_bytes()
        if ref["byte_count"] != len(src) or ref["sha256"] != hashlib.sha256(src).hexdigest():
            raise SystemExit(2)
        wire_in = os.fdopen(os.dup(0), "rb", buffering=0)
        wire_out = os.fdopen(os.dup(1), "wb", buffering=0)
        os.dup2(2, 1)
        def _read_exact(count):
            chunks = bytearray()
            while len(chunks) < count:
                part = wire_in.read(count - len(chunks))
                if not part:
                    raise SystemExit(2)
                chunks.extend(part)
            return bytes(chunks)
        def receive():
            return _read_exact(int.from_bytes(_read_exact(4), "big"))
        def reply(value):
            wire_out.write(encode_frame(encode(value)))
        opening, req_bytes = received_open_request(receive())
        req = opening["request"]
        if "FAKE_BENCH_LOG" in os.environ:
            cell = "cell-two" if "cell-two" in str(Path.cwd()) else "cell-one"
            with Path(os.environ["FAKE_BENCH_LOG"]).open("a", encoding="utf-8") as log:
                log.write(cell + "|" + req["request_id"] + "\\n")
        nonce = opening["session_id"]
        limit = opening["session_work_limit"]
        reply({{"kind": "ready", "sequence": 0, "session_id": nonce,
                "initial_request_sha256": hashlib.sha256(req_bytes).hexdigest(),
                "source_binding": json.loads(src), "session_work_limit": limit}})
        completed = 0
        for ordinal in range(1, 200):
            cmd = decode_body(receive())
            seq = cmd["sequence"]
            if seq != ordinal:
                raise SystemExit(2)
            if cmd["kind"] == "empty":
                reply({{"kind": "empty", "sequence": seq, "session_id": nonce}})
            elif cmd["kind"] == "run":
                if {step_delay_s!r} > 0.0:
                    time.sleep(min({step_delay_s!r} * cmd["work_count"], 0.05))
                completed += cmd["work_count"]
                reply({{"kind": "completed", "sequence": seq, "session_id": nonce,
                        "completed_work": cmd["work_count"], "completed_total_work": completed}})
            elif cmd["kind"] == "finish":
                by_name = {{item["name"]: item for item in req["inputs"]}}
                pairs = sum(1 for nm in by_name if nm.startswith("step_") and nm.endswith("_input"))
                Path("outputs").mkdir(exist_ok=True)
                id_keys = ("name", "contract_id", "media_type", "byte_count", "sha256")
                def cid(item):
                    return {{key: item[key] for key in id_keys}}
                outputs, after_map = [], {{}}
                for decl in req["expected_outputs"]:
                    data = f"cyclic-{{decl['name']}}-{{completed}}".encode("ascii")
                    Path(decl["path"]).write_bytes(data)
                    out = {{**decl, "byte_count": str(len(data)),
                            "sha256": hashlib.sha256(data).hexdigest()}}
                    outputs.append(out)
                    after_map[decl["name"].removeprefix("next_")] = cid(out)
                gen0 = hashlib.sha256(b"gen-0").hexdigest()
                prev_seed = f"gen-{{completed - 1}}".encode("ascii")
                prev_g = gen0 if completed == 1 else hashlib.sha256(prev_seed).hexdigest()
                after_g = hashlib.sha256(f"gen-{{completed}}".encode("ascii")).hexdigest()
                idx = (completed - 1) % pairs
                state_roles = (
                    "parameters",
                    "optimizer_state_tensorpack",
                    "optimizer_state",
                    "neuron_reset_ledger",
                )
                before = {{"update_count": "0", "parameter_generation_id": gen0,
                           **{{role: cid(by_name[role]) for role in state_roles}}}}
                report = {{
                    "capabilities": None,
                    "contract_id": "kamerton:engine_protocol:1.0",
                    "error": None,
                    "request_id": req["request_id"],
                    "request_sha256": hashlib.sha256(req_bytes).hexdigest(),
                    "refusal": None,
                    "verb": "train",
                    "status": "success",
                    "exit_code": 0,
                    "requested_execution": req["requested_execution"],
                    "resolved_execution": req["requested_execution"],
                    "inputs": req["inputs"],
                    "outputs": outputs,
                    "provenance": {{
                        "snapshots": [],
                        "selftest": None,
                        "source_state_configuration_sha256": hashlib.sha256(
                            encode(req["configuration"])
                        ).hexdigest(),
                        "train_steps": [{{
                            "step_ordinal": f"{{idx:08d}}",
                            "loss": 0.5,
                            "incoming_parameter_generation_id": prev_g,
                            "outgoing_parameter_generation_id": after_g,
                            "input_artifact_identity": cid(by_name[f"step_{{idx:08d}}_input"]),
                            "target_artifact_identity": cid(by_name[f"step_{{idx:08d}}_target"]),
                        }}],
                        "update_evidence": {{
                            "before": before,
                            "after": {{
                                "update_count": str(completed),
                                "parameter_generation_id": after_g,
                                **after_map,
                            }},
                            "freeze_selection_artifact_identity": cid(by_name["freeze_selection"]),
                        }},
                    }},
                }}
                payload = encode(report)
                Path("outputs/report.json").write_bytes(payload)
                reply({{"kind": "finished", "sequence": seq, "session_id": nonce,
                        "completed_total_work": completed,
                        "report": {{"name": "report", "contract_id": req["contract_id"],
                                    "media_type": "application/json", "path": "outputs/report.json",
                                    "byte_count": str(len(payload)),
                                    "sha256": hashlib.sha256(payload).hexdigest()}}}})
                raise SystemExit(0)
            else:
                raise SystemExit(2)
    _run_cyclic_session()
    raise SystemExit(0)
{original_body}"""


def fake_cyclic_engine_source(original: str, *, step_delay_s: float = 0.0) -> str:
    """Wrap an existing fake ordinary engine script with cyclic session protocol handling."""
    body = (
        original.split("\n", 1)[1] if original.startswith("#!") and "\n" in original else original
    )
    return _CYCLIC_ENGINE_BODY.format(
        python=os.fspath(Path(sys.executable)),
        original_body=body,
        source_var=SOURCE_BINDING_REFERENCE_VARIABLE,
        source_art=SOURCE_BINDING_ARTIFACT_PATH,
        step_delay_s=step_delay_s,
    )


def _copy_initial_state_inputs(store: FileStore, bundle: Path, work: Path) -> list[JsonValue]:
    init_report = json.loads((bundle / "preparation/outputs/report.json").read_bytes())
    init_outputs = {item["name"]: item for item in init_report["outputs"]}
    inputs: list[JsonValue] = []
    for role, init_role in (
        ("parameters", "initial_parameters"),
        ("optimizer_state_tensorpack", "initial_optimizer_state_tensorpack"),
        ("optimizer_state", "initial_optimizer_state"),
        ("neuron_reset_ledger", "initial_neuron_reset_ledger"),
        ("initialization_record", "initialization_record"),
    ):
        init_ref = init_outputs[init_role]
        data = (bundle / "preparation" / init_ref["path"]).read_bytes()
        target = work / Path(init_ref["path"]).name
        store.create_once_bytes(target, data)
        inputs.append(
            artifact_reference(
                role, target.name, data, init_ref["contract_id"], init_ref["media_type"]
            )
        )
    return inputs


def prepare_cyclic_work_dir(
    store: FileStore,
    bundle: Path,
    work: Path,
    cell_execution: JsonObject,
    *,
    limits: tuple[int, int] = (10, 2),
) -> tuple[JsonObject, JsonObject]:
    """Create an authenticated cyclic train request directory with train_sequence_control."""
    step_limit, pair_count = limits
    protocol = "kamerton:engine_protocol:1.0"
    tensorpack = "kamerton:tensorpack:1.0"
    tp_media = "application/vnd.kamerton.tensorpack.v1"
    profile = json.loads((bundle / "profile.json").read_bytes())
    inputs = _copy_initial_state_inputs(store, bundle, work)
    freeze_bytes = canonical_json_bytes({"frozen": []})
    store.create_once_bytes(work / "freeze_selection.json", freeze_bytes)
    inputs.append(
        artifact_reference(
            "freeze_selection", "freeze_selection.json", freeze_bytes, protocol, "application/json"
        )
    )
    control_bytes = train_sequence_control(step_limit, cycle_length=pair_count)
    store.create_once_bytes(work / "train_sequence_control.json", control_bytes)
    inputs.append(
        artifact_reference(
            TRAIN_SEQUENCE_CONTROL_ROLE,
            "train_sequence_control.json",
            control_bytes,
            protocol,
            "application/json",
        )
    )
    for ordinal in range(pair_count):
        for role in ("input", "target"):
            step_bytes = f"cyclic-{ordinal}-{role}".encode("ascii")
            name = f"step_{ordinal:08d}_{role}"
            store.create_once_bytes(work / f"{name}.ktp", step_bytes)
            inputs.append(artifact_reference(name, f"{name}.ktp", step_bytes, tensorpack, tp_media))
    expected_outputs: list[JsonValue] = [
        output_declaration("next_" + role)
        for role in (
            "parameters",
            "optimizer_state_tensorpack",
            "optimizer_state",
            "neuron_reset_ledger",
        )
    ]
    request = ordinary_request(
        "cyclic-session-req-1",
        "train",
        cell_execution,
        configuration(profile, cell_execution, training=True),
        (inputs, expected_outputs),
    )
    store.create_once_json(work / "request.json", request)
    source_bytes = canonical_json_bytes(SOURCE_BINDING)
    store.create_once_json(work / SOURCE_BINDING_ARTIFACT_PATH, SOURCE_BINDING)
    source_ref: JsonObject = {
        "path": SOURCE_BINDING_ARTIFACT_PATH,
        "byte_count": len(source_bytes),
        "sha256": sha256_bytes(source_bytes),
    }
    return SOURCE_BINDING, source_ref
