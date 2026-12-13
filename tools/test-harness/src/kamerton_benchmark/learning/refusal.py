"""An exit-5 refusal is NOT TESTED only after it joins its advertised false predicate."""

from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ..measurement.measurement_completion import validate_ordinary_document
from ..storage.completion_bytes import (
    open_completion_directory,
    read_captured_file,
    verify_captured_identity,
)
from ..streams import verify_stream_record
from .artifacts import output_payload

# contract: the shared process-exit taxonomy reserves 5 for an honest capability refusal.
CAPABILITY_REFUSAL_EXIT_CODE = 5
# The harness validates against its own checkout's public schemas, like the completion reader.
_SCHEMA_ROOT = Path(__file__).resolve().parents[5]
_DEVICE_KEY = ("engine_id", "backend_id", "provider_id", "device_id")


class LearningPairRefusalError(Exception):
    """Carry admitted refusal evidence; it is neither an engine error nor a learning result."""

    def __init__(self, evidence: JsonObject) -> None:
        super().__init__("authenticated pair capability refusal")
        self.evidence = evidence


def raise_if_pair_refused(
    directory: Path, capabilities: JsonObject, *, completed_step_count: int
) -> None:
    """Other exits keep their failure path; a refusal contradicting its capabilities fails."""
    response = load_json(directory / "worker-response.json", "pair response", canonical=True)
    if response.get("exit_code") != CAPABILITY_REFUSAL_EXIT_CODE:
        return
    if (
        response.get("status") != "failed"
        or response.get("duration_ns") is not None
        or response.get("timing_scope") != "untimed_functional_protocol_smoke"
        or response.get("descendant_cleanup_status")
        != "linux_subreaper_procfs_no_survivor_observed"
    ):
        raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal process did not join untimed")
    for name in ("stdout", "stderr"):
        verify_stream_record(directory, response[name], "refusal " + name)
    request, report = _captured_refusal(directory)
    _verify_refusal_envelope(directory, request, report)
    predicate = _advertised_false_predicate(capabilities, request, report)
    raise LearningPairRefusalError(
        {
            "request": request,
            "report": report,
            "worker_response": response,
            "advertised_predicate": predicate,
            "capability_report_sha256": sha256_bytes(canonical_json_bytes(capabilities)),
            "refusal_phase": request["verb"],
            "completed_training_step_count": completed_step_count,
        }
    )


def _captured_refusal(directory: Path) -> tuple[JsonObject, JsonObject]:
    """Capture request and report only: a refused transaction publishes no final outputs."""
    root_fd = open_completion_directory(directory)
    outputs_fd = -1
    try:
        outputs_fd = open_completion_directory(directory / "outputs")
        files = (
            read_captured_file("request.json", root_fd, "request.json"),
            read_captured_file("outputs/report.json", outputs_fd, "report.json"),
        )
        documents = tuple(parse_json_bytes(file.payload, file.path) for file in files)
        for file, document in zip(files, documents, strict=True):
            if canonical_json_bytes(document) != file.payload:
                raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal bytes are not canonical")
            verify_captured_identity(file)
        return documents[0], documents[1]
    except OSError as error:
        raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal evidence is unreadable") from error
    finally:
        if outputs_fd >= 0:
            os.close(outputs_fd)
        os.close(root_fd)


def _verify_refusal_envelope(directory: Path, request: JsonObject, report: JsonObject) -> None:
    validate_ordinary_document(_SCHEMA_ROOT, request, report=False)
    validate_ordinary_document(_SCHEMA_ROOT, report, report=True)
    if (
        report["status"] != "capability_refused"
        or report["exit_code"] != CAPABILITY_REFUSAL_EXIT_CODE
        or any(
            report[field] != request[field]
            for field in ("contract_id", "request_id", "verb", "inputs", "requested_execution")
        )
        or report["resolved_execution"] != request["requested_execution"]
        or report["request_sha256"] != sha256_bytes(canonical_json_bytes(request))
    ):
        raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal request/route envelope differs")
    for value in require_array(request["inputs"], "refused inputs"):
        role = require_string(require_object(value, "input")["name"], "input role")
        output_payload(directory, {"outputs": request["inputs"]}, role)
    _verify_consumed_state(directory, request, report)
    refusal = require_object(report["refusal"], "capability refusal")
    records = import_module("kamerton_canonical.runner.protocol.report_records")
    errors = import_module("kamerton_canonical.errors")
    try:
        records.CapabilityRefusal(
            reason_code=require_string(refusal["reason_code"], "refusal reason"),
            explanation=require_string(refusal["explanation"], "refusal explanation"),
            capability_predicate_id=require_string(refusal["capability_predicate_id"], "predicate"),
            predicate_value=False,
        )
    except errors.CanonicalReferenceError as error:
        raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal fields are invalid") from error


def _verify_consumed_state(directory: Path, request: JsonObject, report: JsonObject) -> None:
    """A refusal may precede state consumption; any claimed consumption must authenticate."""
    producing_configuration = None
    if any(
        require_object(value, "input")["name"] == "optimizer_state"
        for value in require_array(request["inputs"], "inputs")
    ):
        descriptor = parse_json_bytes(
            output_payload(directory, {"outputs": request["inputs"]}, "optimizer_state"),
            "consumed state",
        )
        producing_configuration = descriptor["configuration_sha256"]
    reported = require_object(report["provenance"], "refusal provenance")[
        "source_state_configuration_sha256"
    ]
    if reported is not None and reported != producing_configuration:
        raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal state configuration differs")


def _advertised_false_predicate(
    capability_report: JsonObject, request: JsonObject, report: JsonObject
) -> JsonObject:
    capabilities = require_object(capability_report["capabilities"], "admitted capabilities")
    execution = require_object(request["requested_execution"], "execution")
    devices = [
        require_object(value, "device")
        for value in require_array(capabilities["device_rows"], "devices")
        if all(
            require_object(value, "device").get(field) == execution[field] for field in _DEVICE_KEY
        )
    ]
    if len(devices) != 1:
        raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal device is missing or ambiguous")
    refusal = require_object(report["refusal"], "refusal")
    rows = [
        require_object(value, "predicate")
        for value in require_array(capabilities["predicate_rows"], "predicates")
        if require_object(value, "predicate").get("predicate_id")
        == refusal["capability_predicate_id"]
    ]
    if len(rows) != 1 or rows[0]["predicate_value"] is not False:
        raise BenchmarkError("BENCH_LEARNING_REFUSAL", "refusal contradicts advertised predicate")
    if any(
        rows[0].get(field) != devices[0].get(field) for field in (*_DEVICE_KEY, "target_identity")
    ):
        raise BenchmarkError(
            "BENCH_LEARNING_REFUSAL", "refusal predicate belongs to another device"
        )
    return rows[0]
