"""Authenticate the shared start, consumed outputs and held-out loss through public artifacts."""

from __future__ import annotations

import math
import os
import struct
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..ordinary.ordinary_requests import artifact_reference
from ..ordinary.ordinary_train import INITIAL_ROLES, consume_completion
from ..runtime.route_inputs import authenticated_reference
from ..storage.completion_bytes import (
    open_completion_directory,
    prepare_completion,
    verify_captured_identity,
)

TENSORPACK_CONTRACT = "kamerton:tensorpack:1.0"
TENSORPACK_MEDIA = "application/vnd.kamerton.tensorpack.v1"


class LearningCompletion(NamedTuple):
    report: JsonObject
    outputs: dict[str, bytes]


def output_payload(directory: Path, report: JsonObject, role: str) -> bytes:
    """Reauthenticate one consumed output before using or copying it again."""
    rows = [
        require_object(value, "output")
        for value in require_array(report["outputs"], "outputs")
        if require_object(value, "output")["name"] == role
    ]
    if len(rows) != 1:
        raise BenchmarkError("BENCH_LEARNING_ARTIFACT", "exact output role is missing or repeated")
    row = rows[0]
    relative = validate_relative_path(require_string(row["path"], "output path"), "output")
    payload = read_regular_file(directory / relative)
    if row["byte_count"] != str(len(payload)) or row["sha256"] != sha256_bytes(payload):
        raise BenchmarkError("BENCH_LEARNING_ARTIFACT", "consumed output changed")
    return payload


def compare_initial_state(
    root: Path, directory: Path, report: JsonObject, expected: JsonObject
) -> JsonObject:
    """Compare every initial member BEFORE step 1, including moments, ages and lineage."""
    require_exact_fields(expected, frozenset(INITIAL_ROLES.values()), "reference initial state")
    identities: JsonObject = {}
    for role in INITIAL_ROLES.values():
        reference_bytes = authenticated_reference(
            root, require_object(expected[role], "reference initial member")
        )
        actual_bytes = output_payload(directory, report, role)
        actual_identity, reference_identity = actual_bytes, reference_bytes
        if role == "initial_optimizer_state":
            actual_identity = _optimizer_identity(actual_bytes)
            reference_identity = _optimizer_identity(reference_bytes)
            _require_local_configuration(directory, actual_bytes)
        if actual_identity != reference_identity:
            raise BenchmarkError("BENCH_LEARNING_START", "initial member differs: " + role)
        identities[role] = {
            "byte_count": len(actual_bytes),
            "sha256": sha256_bytes(actual_bytes),
            "reference_sha256": sha256_bytes(reference_bytes),
            "comparison_sha256": sha256_bytes(actual_identity),
        }
    return identities


def _require_local_configuration(directory: Path, descriptor_bytes: bytes) -> None:
    """The one excluded field must still name this route's actual init configuration."""
    request = load_json(directory / "request.json", "actual init request", canonical=True)
    descriptor = parse_json_bytes(descriptor_bytes, "actual optimizer state")
    configuration = require_object(request["configuration"], "init configuration")
    if descriptor.get("configuration_sha256") != sha256_bytes(canonical_json_bytes(configuration)):
        raise BenchmarkError("BENCH_LEARNING_START", "initial optimizer configuration differs")


def _optimizer_identity(payload: bytes) -> bytes:
    """Keep every numerical and continuation field; only the route-local hash is dropped."""
    state_artifact = import_module("kamerton_canonical.optimizer.state_persistence.state_artifact")
    errors = import_module("kamerton_canonical.errors")
    try:
        state_artifact.decode_optimizer_state_artifact(
            payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
        )
    except errors.CanonicalReferenceError as error:
        raise BenchmarkError(
            "BENCH_LEARNING_START", "initial member differs: initial_optimizer_state"
        ) from error
    descriptor = parse_json_bytes(payload, "initial optimizer state")
    del descriptor["configuration_sha256"]
    return canonical_json_bytes(descriptor)


def decode_loss_scalar(payload: bytes) -> float:
    """Decode the engine's single native FP32 scalar loss TensorPack."""
    tensorpack = import_module("kamerton_canonical.tensorpack")
    try:
        records = tensorpack.decode_tensorpack(
            payload,
            expected_sha256=sha256_bytes(payload),
            resource_budget=tensorpack.TensorPackResourceBudget(
                maximum_file_byte_count=len(payload),
                maximum_tensor_count=1,
                maximum_total_payload_byte_count=len(payload),
            ),
        )
    except tensorpack.TensorPackFormatError as error:
        raise BenchmarkError(
            "BENCH_LEARNING_LOSS", "native loss TensorPack is malformed"
        ) from error
    if len(records) != 1:
        raise BenchmarkError("BENCH_LEARNING_LOSS", "loss needs exactly one scalar")
    record = records[0]
    if record.name != "loss" or record.dtype != tensorpack.TensorDType.FP32 or record.shape != ():
        raise BenchmarkError("BENCH_LEARNING_LOSS", "loss is not the native FP32 scalar")
    return float(struct.unpack("<f", record.payload)[0])


def read_loss(payload: bytes) -> float:
    """Read the engine's single native FP32 scalar loss, not a harness replacement."""
    value = decode_loss_scalar(payload)
    if not math.isfinite(value) or value < 0:
        raise BenchmarkError("BENCH_LEARNING_LOSS", "loss must be finite and nonnegative")
    return value


def heldout_references(root: Path, profile: JsonObject, heldout: tuple[JsonObject, ...]) -> None:
    """Refuse empty or training-overlapping held-out operands before any engine call."""
    training = {
        require_object(require_object(value, "step")["input"], "training input")["sha256"]
        for value in require_array(profile["steps"], "training steps")
    }
    if not heldout:
        raise BenchmarkError("BENCH_LEARNING_HELDOUT", "held-out batches are required")
    for step in heldout:
        require_exact_fields(step, frozenset({"input", "target"}), "held-out batch")
        for role in ("input", "target"):
            reference = require_object(step[role], "held-out reference")
            authenticated_reference(root, reference)
            if role == "input" and reference["sha256"] in training:
                raise BenchmarkError("BENCH_LEARNING_HELDOUT", "held-out input occurs in training")


def input_declarations(payloads: dict[str, bytes]) -> list[JsonValue]:
    """Declare ordinary TensorPack inputs without selecting any numerical computation."""
    return [
        artifact_reference(role, "inputs/" + role, payload, TENSORPACK_CONTRACT, TENSORPACK_MEDIA)
        for role, payload in payloads.items()
    ]


def consume_learning_outputs(directory: Path) -> LearningCompletion:
    """Keep the exact immutable bytes admitted by the existing completion verifier."""
    root_fd = open_completion_directory(directory)
    try:
        plan = prepare_completion(root_fd)
        try:
            completed = plan.consume()
            report = consume_completion(directory, completed, generic=True)
            files = {file.path: file.payload for file in completed.files}
            outputs = {
                require_string(require_object(value, "output")["name"], "output role"): files[
                    require_string(require_object(value, "output")["path"], "output path")
                ]
                for value in require_array(report["outputs"], "outputs")
            }
            for file in completed.files:
                verify_captured_identity(file)
            return LearningCompletion(report, outputs)
        finally:
            plan.close()
    finally:
        os.close(root_fd)


def verify_segment_start(directory: Path, initial: JsonObject) -> None:
    """Require the copied train inputs to be the start that actually passed comparison."""
    request = load_json(directory / "request.json", "train request", canonical=True)
    inputs = require_array(request["inputs"], "train inputs")
    for role, initial_role in INITIAL_ROLES.items():
        payload = output_payload(directory, {"outputs": inputs}, role)
        expected = require_object(initial[initial_role], "compared initial member")
        if expected["sha256"] != sha256_bytes(payload):
            raise BenchmarkError("BENCH_LEARNING_START", "copied start differs: " + role)


def train_step_losses(report: JsonObject) -> list[JsonValue]:
    """The engine-reported per-step training losses, kept as diagnosis beside the verdict."""
    provenance = require_object(report["provenance"], "train provenance")
    return [
        require_object(value, "train step")["loss"]
        for value in require_array(provenance["train_steps"], "train steps")
    ]
