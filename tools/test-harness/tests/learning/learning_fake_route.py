"""TEST_ONLY fake ordinary routes at the worker seam; they never stand for an engine."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from benchmark_fake_engine import fake_capability_fixture
from benchmark_support import write_stream_in_directory
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_canonical.configuration import (
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_sha256,
    parse_configuration,
    validate_configuration,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)

FAKE_EXECUTION: JsonObject = {
    "accumulation_dtype": "fp32",
    "backend_id": "cpu_scalar",
    "compute_dtype": "bf16",
    "configuration_id": "dotnet_educational_cpu_scalar_bf16",
    "device_id": "host_cpu",
    "engine_id": "dotnet_educational",
    "master_dtype": "fp32",
    "materialization_permission": "forbid",
    "provider_id": "project_owned_scalar",
    "storage_dtype": "bf16",
    "target_id": "cpu",
}
FAKE_ROUTE_PREFIX = "dotnet_educational.cpu_scalar.project_owned_scalar."
LEARNS, STALLS = "learns", "stalls"


def _success_response(directory: Path) -> JsonObject:
    return {
        "status": "succeeded",
        "exit_code": 0,
        "duration_ns": None,
        "timing_scope": "untimed_functional_protocol_smoke",
        "descendant_cleanup_status": "linux_subreaper_procfs_no_survivor_observed",
        "stdout": write_stream_in_directory(directory, b""),
        "stderr": write_stream_in_directory(directory, b""),
    }


_STATE_ROLES = (
    "parameters",
    "optimizer_state_tensorpack",
    "optimizer_state",
    "neuron_reset_ledger",
)


def tensorpack(name: str, values: np.ndarray) -> bytes:
    """One little-endian FP32 record; shape () encodes a scalar."""
    array = np.array(values, dtype="<f4", order="C")  # keeps shape () for a scalar
    return encode_tensorpack(
        (
            TensorRecord(
                name=name, dtype=TensorDType.FP32, shape=array.shape, payload=array.tobytes()
            ),
        )
    )


def fp32_array(payload: bytes) -> np.ndarray:
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=len(payload),
        maximum_tensor_count=1,
        maximum_total_payload_byte_count=len(payload),
    )
    record = decode_tensorpack(
        payload, expected_sha256=hashlib.sha256(payload).hexdigest(), resource_budget=budget
    )[0]
    return np.frombuffer(record.payload, dtype="<f4").reshape(record.shape)


def optimizer_descriptor(configuration: JsonObject, *, state: bytes, ledger: bytes) -> bytes:
    """A real canonical descriptor over explicitly synthetic state payload identities."""
    payload = canonical_json_bytes(configuration)
    record = validate_configuration(
        parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
    )
    compatibility = derive_optimizer_state_compatibility(record)
    return encode_optimizer_state_artifact(
        OptimizerStateArtifact(
            configuration_sha256=hashlib.sha256(payload).hexdigest(),
            optimizer_state_compatibility=compatibility,
            optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
                compatibility
            ),
            optimizer_variant=compatibility.optimizer_variant,
            parameter_generation_id="b" * 64,
            state_tensorpack=payload_identity(state),
            neuron_reset_generation_ledger=payload_identity(ledger),
        )
    )


def initial_payloads(configuration: JsonObject, shape: tuple[int, int]) -> dict[str, bytes]:
    """The one shared fake start, in the PROTOCOL init output order."""
    state = tensorpack("moments", np.zeros(shape))
    ledger = b"TEST_ONLY_initial_neuron_reset_ledger"
    return {
        "initial_parameters": tensorpack("weights", np.zeros(shape)),
        "initial_optimizer_state_tensorpack": state,
        "initialization_record": b"TEST_ONLY_initialization_record",
        "initial_neuron_reset_ledger": ledger,
        "initial_optimizer_state": optimizer_descriptor(configuration, state=state, ledger=ledger),
    }


class FakeLearningRoute:
    """Record each ordinary call and answer it with schema-valid synthetic artifacts.

    ``learns`` fits the teacher by least squares; ``stalls`` keeps its start. Either way the
    held-out loss is this fake's own mean squared error, the harness only reads it.
    """

    def __init__(self, bundle: Path, behaviour: str, shape: tuple[int, int]) -> None:
        self.bundle = bundle
        self.behaviour = behaviour
        self.shape = shape
        self.calls: list[str] = []
        self.capabilities, self.evidence = fake_capability_fixture()
        self.training_status = "implemented"
        self.refusal: tuple[str, str, int] | None = None
        self.initial_mutation: str | None = None

    def execute(
        self,
        relative_work_directory: str,
        _timeout_seconds: int,
        operation: str = "capabilities",
        *,
        measure: bool | None = None,
        deadline_ns: int | None = None,
    ) -> JsonObject:
        assert measure is False
        del deadline_ns
        self.calls.append(operation)
        directory = self.bundle / relative_work_directory
        request_bytes = (directory / "request.json").read_bytes()
        request = load_json(directory / "request.json", "TEST_ONLY request")
        if self.refusal is not None and self.refusal[0] == operation:
            return self._refuse(directory, request, request_bytes)
        outputs: dict[str, bytes]
        provenance = _provenance()
        if operation == "capabilities":
            outputs = {"capability_evidence": canonical_json_bytes(self.evidence)}
        elif operation == "init":
            outputs = initial_payloads(_configuration(request), self.shape)
            if self.initial_mutation is not None:
                outputs[self.initial_mutation] += b" changed"
        elif operation == "train":
            outputs = self._train(directory, request)
        else:
            outputs = self._forward(directory)
        report = _report(request, request_bytes, _write_outputs(directory, request, outputs))
        if operation == "capabilities":
            report["capabilities"] = self._advertised()
        elif operation == "train":
            report["provenance"] = _train_provenance(directory, request, report)
        else:
            report["provenance"] = provenance
        (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))
        return _success_response(directory)

    def _advertised(self) -> JsonObject:
        capabilities = dict(self.capabilities)
        rows = require_array(capabilities["training_state_residency"], "residency")
        capabilities["training_state_residency"] = [
            {**require_object(row, "row"), "status": self.training_status} for row in rows
        ]
        return capabilities

    def _train(self, directory: Path, request: JsonObject) -> dict[str, bytes]:
        inputs = _inputs(directory, request)
        weights = fp32_array(inputs["parameters"])
        if self.behaviour == LEARNS:
            features = np.concatenate(
                [fp32_array(inputs[role]) for role in _step_roles(inputs, "input")]
            )
            targets = np.concatenate(
                [fp32_array(inputs[role]) for role in _step_roles(inputs, "target")]
            )
            weights = np.linalg.lstsq(features, targets, rcond=None)[0]
        state = tensorpack("moments", np.full(self.shape, 0.5))
        ledger = b"TEST_ONLY_next_neuron_reset_ledger"
        return {
            "next_parameters": tensorpack("weights", weights),
            "next_optimizer_state_tensorpack": state,
            "next_optimizer_state": optimizer_descriptor(
                _configuration(request), state=state, ledger=ledger
            ),
            "next_neuron_reset_ledger": ledger,
        }

    def _forward(self, directory: Path) -> dict[str, bytes]:
        features = fp32_array((directory / "inputs/input").read_bytes())
        prediction = features @ fp32_array((directory / "inputs/parameters").read_bytes())
        targets = fp32_array((directory / "inputs/target").read_bytes())
        loss = np.mean(np.square(prediction - targets), dtype=np.float64)
        return {
            "output": tensorpack("output", prediction),
            "loss": tensorpack("loss", np.asarray(loss)),
        }

    def _refuse(self, directory: Path, request: JsonObject, request_bytes: bytes) -> JsonObject:
        assert self.refusal is not None
        _verb, predicate, exit_code = self.refusal
        report = _report(request, request_bytes, [])
        report.update(
            status="capability_refused",
            exit_code=exit_code,
            refusal={
                "reason_code": "TEST_ONLY_PAIR_UNAVAILABLE",
                "explanation": "Synthetic pair predicate is false.",
                "capability_predicate_id": FAKE_ROUTE_PREFIX + predicate,
                "predicate_value": False,
            },
        )
        (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))
        return {**_success_response(directory), "status": "failed", "exit_code": exit_code}


def _configuration(request: JsonObject) -> JsonObject:
    return require_object(request["configuration"], "TEST_ONLY configuration")


def _inputs(directory: Path, request: JsonObject) -> dict[str, bytes]:
    return {
        str(require_object(value, "input")["name"]): (
            directory / str(require_object(value, "input")["path"])
        ).read_bytes()
        for value in require_array(request["inputs"], "inputs")
    }


def _step_roles(inputs: dict[str, bytes], role: str) -> list[str]:
    return sorted(name for name in inputs if name.startswith("step_") and name.endswith(role))


def _write_outputs(
    directory: Path, request: JsonObject, payloads: dict[str, bytes]
) -> list[JsonValue]:
    outputs: list[JsonValue] = []
    for value in require_array(request["expected_outputs"], "declarations"):
        declaration = require_object(value, "declaration")
        payload = payloads[str(declaration["name"])]
        (directory / str(declaration["path"])).write_bytes(payload)
        outputs.append(
            {
                **declaration,
                "byte_count": str(len(payload)),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return outputs


def _provenance() -> JsonObject:
    return {
        "snapshots": [],
        "train_steps": [],
        "selftest": None,
        "source_state_configuration_sha256": None,
        "update_evidence": None,
    }


def _report(request: JsonObject, request_bytes: bytes, outputs: list[JsonValue]) -> JsonObject:
    return {
        "capabilities": None,
        "contract_id": request["contract_id"],
        "error": None,
        "exit_code": 0,
        "inputs": request["inputs"],
        "outputs": outputs,
        "provenance": _provenance(),
        "refusal": None,
        "request_id": request["request_id"],
        "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
        "requested_execution": request["requested_execution"],
        "resolved_execution": request["requested_execution"],
        "status": "success",
        "verb": request["verb"],
    }


def _train_provenance(directory: Path, request: JsonObject, report: JsonObject) -> JsonObject:
    def identity(reference: JsonValue) -> JsonObject:
        return {
            field: value
            for field, value in require_object(reference, "reference").items()
            if field != "path"
        }

    inputs = {
        str(require_object(row, "input")["name"]): row
        for row in require_array(request["inputs"], "inputs")
    }
    outputs = {
        str(require_object(row, "output")["name"]): row
        for row in require_array(report["outputs"], "outputs")
    }
    count = len(_step_roles(_inputs(directory, request), "input"))
    steps: list[JsonValue] = [
        {
            "step_ordinal": f"{ordinal:08d}",
            "input_artifact_identity": identity(inputs[f"step_{ordinal:08d}_input"]),
            "target_artifact_identity": identity(inputs[f"step_{ordinal:08d}_target"]),
            "loss": 1.0 / (ordinal + 1),
            "incoming_parameter_generation_id": f"{ordinal:064x}",
            "outgoing_parameter_generation_id": f"{ordinal + 1:064x}",
        }
        for ordinal in range(count)
    ]
    before: JsonObject = {role: identity(inputs[role]) for role in _STATE_ROLES}
    after: JsonObject = {role: identity(outputs["next_" + role]) for role in _STATE_ROLES}
    before.update(parameter_generation_id="0" * 64, update_count="0")
    after.update(parameter_generation_id=f"{count:064x}", update_count=str(count))
    return {
        **_provenance(),
        "train_steps": steps,
        "update_evidence": {
            "before": before,
            "after": after,
            "freeze_selection_artifact_identity": identity(inputs["freeze_selection"]),
        },
    }
