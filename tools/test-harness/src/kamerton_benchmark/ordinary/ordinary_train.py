"""dotnet_educational ordinary completion authentication and independent diagnostic replay."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from ..comparison.trained_weights import TrainedWeightsProof
from ..comparison.weight_layout import verify_trained_weight_layout
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    open_parent_at,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_public_document,
    validate_relative_path,
)
from ..measurement.measurement_completion import validate_ordinary_document
from ..storage.completion_bytes import (
    CapturedFile,
    CompletedBytes,
    forward_parameter_identity,
    forward_parameter_limit,
    forward_tensor_identity,
    forward_tensor_limit,
    open_completion_directory,
    prepare_completion,
    read_captured_file,
    read_payload_record_at,
    read_streamed_file,
    train_optimizer_state_identity,
    train_optimizer_state_limit,
    train_parameter_identity,
    train_parameter_limit,
    verify_captured_identity,
)
from ..storage.payload_records import verify_payload_record
from ..time_budget.train_sequence_inputs import (
    TRAIN_SEQUENCE_CONTROL_ROLE,
    verify_cyclic_train_control_file,
    verify_cyclic_train_work,
    verify_state_artifact_joins,
)

PROTOCOL = "kamerton:engine_protocol:1.0"
TENSORPACK = "kamerton:tensorpack:1.0"


INITIAL_ROLES = {
    "parameters": "initial_parameters",
    "optimizer_state_tensorpack": "initial_optimizer_state_tensorpack",
    "optimizer_state": "initial_optimizer_state",
    "neuron_reset_ledger": "initial_neuron_reset_ledger",
    "initialization_record": "initialization_record",
}


def consume_completion(
    directory: Path,
    completed: CompletedBytes | None = None,
    *,
    generic: bool = False,
    accept_records: bool = False,
    proof: TrainedWeightsProof | None = None,
) -> JsonObject:
    """Authenticate consumed bytes after timing, or replay without engine execution.

    ``accept_records`` is for replay of retained evidence only: a declared large payload whose
    bytes the harness replaced by its record is authenticated through that record.
    """
    if completed is not None:
        return _verify_completion(completed, generic=generic, proof=proof)
    root_fd = open_completion_directory(directory)
    try:
        plan = prepare_completion(root_fd, accept_records=accept_records)
        try:
            captured = plan.consume()
            try:
                return _verify_completion(captured, generic=generic, proof=proof)
            finally:
                captured.close()
        finally:
            plan.close()
    finally:
        os.close(root_fd)


def _canonical_captured(file: CapturedFile, description: str) -> JsonObject:
    document = parse_json_bytes(file.payload, description)
    if canonical_json_bytes(document) != file.payload:
        raise BenchmarkError("BENCH_JSON_CANONICAL", f"{description} is not canonical JSON")
    return document


def _verify_cyclic_control_if_present(
    root_fd: int, request: JsonObject, report: JsonObject, proof: TrainedWeightsProof | None
) -> None:
    if request["verb"] != "train":
        return
    raw_inputs = [
        require_object(value, "input") for value in require_array(request["inputs"], "inputs")
    ]
    by_name = {require_string(value["name"], "name"): value for value in raw_inputs}
    if len(by_name) != len(raw_inputs):
        raise BenchmarkError("BENCH_TRAIN_COUNT", "ordinary train input roles contain duplicates")
    if TRAIN_SEQUENCE_CONTROL_ROLE in by_name:
        verify_cyclic_train_control_file(
            root_fd,
            by_name,
            report,
            acknowledged_prefix=None if proof is None else (proof.completed, proof.work_limit),
        )


def _verify_completion(
    completed: CompletedBytes, *, generic: bool = False, proof: TrainedWeightsProof | None = None
) -> JsonObject:
    for file in (completed.request, *completed.files):
        verify_captured_identity(file)
    request = _canonical_captured(completed.request, "ordinary request")
    files = {file.path: file for file in completed.files}
    report = _canonical_captured(files["outputs/report.json"], "ordinary report")
    verify_report_envelope(request, report, generic=generic, proof=proof)
    for value in require_array(request["inputs"], "inputs"):
        reference = require_object(value, "input")
        if completed.recorded is not None and _recorded_input(
            completed.root_fd, reference, request
        ):
            continue
        _authenticate_input(
            completed.root_fd,
            reference,
            stream_states=completed.stream_states,
            request=request,
        )
    _verify_cyclic_control_if_present(completed.root_fd, request, report, proof)
    # verify_report_envelope already joined the ordered output declarations and paths exactly.
    for value in require_array(report["outputs"], "outputs"):
        reference = require_object(value, "output")
        path = require_string(reference["path"], "declared path")
        if completed.recorded is not None and path in completed.recorded:
            if proof is not None:
                raise BenchmarkError(
                    "BENCH_TRAIN_ARTIFACT", "comparison requires the trained weight bytes"
                )
            verify_payload_record(completed.recorded[path], request, "outputs", reference)
            continue
        captured = files.get(path)
        if captured is None:
            raise BenchmarkError("BENCH_TRAIN_COMPLETION", "declared output was not consumed")
        _authenticate_reference(captured, reference)
        if proof is not None:
            verify_trained_weight_layout(request, reference, captured)
    for file in (completed.request, *completed.files):
        verify_captured_identity(file)
    return report


def _has_train_sequence_control(request: JsonObject) -> bool:
    return request.get("verb") == "train" and any(
        isinstance(value, dict) and value.get("name") == TRAIN_SEQUENCE_CONTROL_ROLE
        for value in require_array(request["inputs"], "inputs")
    )


def _validate_wire(
    root: Path,
    request: JsonObject,
    report: JsonObject,
    generic: bool,
    proof: TrainedWeightsProof | None,
) -> None:
    if generic or _has_train_sequence_control(request):
        validate_ordinary_document(root, request, report=False, proof=proof)
        validate_ordinary_document(root, report, report=True, proof=proof)
    else:
        validate_public_document(root, "cell-artifact-manifest.schema.json", request)
        validate_public_document(root, "cell-artifact-manifest.schema.json", report)


def verify_report_envelope(
    request: JsonObject,
    report: JsonObject,
    *,
    generic: bool = True,
    proof: TrainedWeightsProof | None = None,
) -> None:
    """The same ordinary report/work checks, independently of whether state bytes are retained."""
    _validate_wire(Path(__file__).resolve().parents[5], request, report, generic, proof)
    if (
        report.get("request_id") != request["request_id"]
        or report.get("request_sha256") != sha256_bytes(canonical_json_bytes(request))
        or report.get("verb") != request["verb"]
        or report.get("exit_code") != 0
        or report.get("status") != "success"
        or report.get("requested_execution") != request["requested_execution"]
        or report.get("resolved_execution") != request["requested_execution"]
        or report.get("inputs") != request["inputs"]
    ):
        raise BenchmarkError("BENCH_TRAIN_COMPLETION", "ordinary completion envelope differs")
    outputs = require_array(report["outputs"], "outputs")
    declarations = require_array(request["expected_outputs"], "declared outputs")
    if len(outputs) != len(declarations) or any(
        require_object(output, "output")[name] != require_object(declared, "declaration")[name]
        for output, declared in zip(outputs, declarations, strict=True)
        for name in ("name", "path", "contract_id", "media_type")
    ):
        raise BenchmarkError("BENCH_TRAIN_COMPLETION", "ordinary output declaration differs")
    if request["verb"] == "train":
        _verify_train_work(request, report, proof)


def _recorded_input(root_fd: int, reference: JsonObject, request: JsonObject) -> bool:
    """Replay only: authenticate an absent large input through its retained record."""
    relative = validate_relative_path(require_string(reference["path"], "path"), "input")
    parent, leaf = open_parent_at(root_fd, PurePosixPath(relative).parts, create=False)
    try:
        record = read_payload_record_at(parent, leaf)
    finally:
        os.close(parent)
    if record is None:
        return False
    verify_payload_record(record, request, "inputs", reference)
    return True


def _streamed_input_limit(request: JsonObject | None, reference: JsonObject) -> int | None:
    if request is None or int(str(reference["byte_count"])) <= MAXIMUM_JSON_BYTES:
        return None
    key = (request.get("verb"), reference.get("name"))
    if key == ("forward", "parameters"):
        forward_parameter_identity(request, reference)
        return forward_parameter_limit(request, reference)
    if key[0] == "forward" and forward_tensor_limit(request, reference) is not None:
        return forward_tensor_identity(request, reference)[0]
    if key == ("train", "parameters"):
        train_parameter_identity(request, reference)
        return train_parameter_limit(request, reference)
    if key == ("train", "optimizer_state_tensorpack"):
        train_optimizer_state_identity(request, reference)
        return train_optimizer_state_limit(request, reference)
    return None


def _authenticate_input(
    root_fd: int,
    reference: JsonObject,
    *,
    stream_states: bool = False,
    request: JsonObject | None = None,
) -> None:
    relative = validate_relative_path(
        require_string(reference["path"], "path"), "ordinary artifact"
    )
    parent, leaf = open_parent_at(root_fd, PurePosixPath(relative).parts, create=False)
    try:
        limit = None if stream_states else _streamed_input_limit(request, reference)
        captured = (
            read_streamed_file(relative, parent, leaf, maximum_bytes=limit)
            if (stream_states or limit is not None)
            and reference.get("media_type") == "application/vnd.kamerton.tensorpack.v1"
            else read_captured_file(relative, parent, leaf)
        )
        try:
            _authenticate_reference(captured, reference)
            verify_captured_identity(captured)
        finally:
            if captured.streamed_descriptor is not None:
                os.close(captured.streamed_descriptor)
    finally:
        os.close(parent)


def _authenticate_reference(captured: CapturedFile, reference: JsonObject) -> None:
    record = captured.record()
    if (
        reference.get("byte_count") != str(record["byte_count"])
        or reference.get("sha256") != record["sha256"]
    ):
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "ordinary artifact identity differs")


def _verify_train_work(
    request: JsonObject, report: JsonObject, proof: TrainedWeightsProof | None = None
) -> None:
    raw_inputs = [
        require_object(value, "input") for value in require_array(request["inputs"], "inputs")
    ]
    inputs = {require_string(value["name"], "name"): value for value in raw_inputs}
    if len(inputs) != len(raw_inputs):
        raise BenchmarkError("BENCH_TRAIN_COUNT", "ordinary train input roles contain duplicates")
    if proof is not None:
        proof.verify_steps(inputs, report)
        return
    if TRAIN_SEQUENCE_CONTROL_ROLE in inputs:
        verify_cyclic_train_work(inputs, report)
        return
    provenance = require_object(report["provenance"], "provenance")
    steps = require_array(provenance["train_steps"], "train steps")
    if not steps or len(inputs) != 6 + 2 * len(steps):
        raise BenchmarkError("BENCH_TRAIN_COUNT", "ordinary train count/roles differ")
    previous: str | None = None
    for ordinal, value in enumerate(steps):
        step = require_object(value, "step")
        if step["step_ordinal"] != f"{ordinal:08d}":
            raise BenchmarkError("BENCH_TRAIN_COUNT", "ordinary train step order differs")
        for role in ("input", "target"):
            reference = inputs[f"step_{ordinal:08d}_{role}"]
            identity = {
                name: reference[name]
                for name in ("name", "contract_id", "media_type", "byte_count", "sha256")
            }
            if step[f"{role}_artifact_identity"] != identity:
                raise BenchmarkError("BENCH_TRAIN_COUNT", "ordinary train input identity differs")
        incoming = require_string(step["incoming_parameter_generation_id"], "incoming generation")
        outgoing = require_string(step["outgoing_parameter_generation_id"], "outgoing generation")
        if incoming == outgoing or (previous is not None and incoming != previous):
            raise BenchmarkError("BENCH_TRAIN_STATE", "train state did not continuously advance")
        previous = outgoing
    _verify_update_join(inputs, steps, report, previous)


def _verify_update_join(
    inputs: dict[str, JsonObject], steps: list[JsonValue], report: JsonObject, previous: str | None
) -> None:
    provenance = require_object(report["provenance"], "provenance")
    evidence = require_object(provenance["update_evidence"], "update evidence")
    before = require_object(evidence["before"], "before state")
    after = require_object(evidence["after"], "after state")
    if int(require_string(after["update_count"], "final count")) - int(
        require_string(before["update_count"], "source count")
    ) != len(steps):
        raise BenchmarkError("BENCH_TRAIN_COUNT", "optimizer update count differs")
    verify_state_artifact_joins(inputs, report, before, after)
    if (
        after["parameter_generation_id"] != previous
        or before["parameter_generation_id"]
        != require_object(steps[0], "first step")["incoming_parameter_generation_id"]
    ):
        raise BenchmarkError("BENCH_TRAIN_STATE", "update evidence generation join differs")


__all__ = [
    "INITIAL_ROLES",
    "consume_completion",
]
