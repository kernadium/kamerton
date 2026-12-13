"""Closed persisted producer report wire joins; engines retain live authority."""

import json
import re
from dataclasses import dataclass, replace
from typing import Any, cast

import rfc8785

from ...errors import CanonicalReferenceError
from .consumed_versions import VERSION_CATEGORIES, ConsumedVersions, consumed_versions_from_document
from .record_errors import RecordAdmissionError, invalid
from .record_formats import _PROTOCOL, _TENSORPACK
from .record_identity import content_identity
from .report_records import deserialize_report, serialize_report
from .request_records import ParsedRequest, RequestArtifactReference
from .update_records import producer_object, require_digest, validate_provenance_shape

_PROTOCOL_CONTRACT = "kamerton:engine_protocol:1.0"
PROTOCOL_CONTRACT = _PROTOCOL[0]
TENSORPACK_CONTRACT, TENSORPACK_MEDIA_TYPE = _TENSORPACK
_DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_COUNT = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)


def _require_snapshot_versions(snapshot: dict[str, Any]) -> None:
    try:
        consumed_versions_from_document({name: snapshot[name] for name in VERSION_CATEGORIES})
    except CanonicalReferenceError as error:
        raise RecordAdmissionError("io_or_format_error", 4, str(error)) from error


def producer_snapshots(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate snapshot representation before consumer-specific live-state joins."""

    snapshots = report["provenance"]["snapshots"]
    if type(snapshots) is not list:
        raise RecordAdmissionError("io_or_format_error", 4, "producer snapshots must be an array")
    digests = {
        "configuration_sha256",
        "parameter_inventory_sha256",
        "parameter_generation_id",
        "parameter_fingerprint_sha256",
    }
    names = digests | {
        *VERSION_CATEGORIES,
        "optimizer_state_identity",
        "prng_identity",
        "input_artifact_identities",
        "target_artifact_identity",
        "execution_identities",
        "producer_identity",
        "snapshot_identity",
        "payload_inventory_identity",
    }
    for value in snapshots:
        snapshot = producer_object(value, names)
        _require_snapshot_versions(snapshot)
        if any(
            type(snapshot[name]) is not str or not _DIGEST.fullmatch(snapshot[name])
            for name in digests
        ):
            raise RecordAdmissionError(
                "io_or_format_error", 4, "producer snapshot digest is malformed"
            )
        if (
            type(snapshot["input_artifact_identities"]) is not list
            or any(type(item) is not dict for item in snapshot["input_artifact_identities"])
            or any(
                snapshot[name] is not None and type(snapshot[name]) is not dict
                for name in (
                    "target_artifact_identity",
                    "optimizer_state_identity",
                    "prng_identity",
                )
            )
            or any(
                type(snapshot[name]) is not dict
                for name in (
                    "execution_identities",
                    "producer_identity",
                    "payload_inventory_identity",
                )
            )
        ):
            raise RecordAdmissionError(
                "io_or_format_error", 4, "producer snapshot container type differs"
            )
        identity = producer_object(
            snapshot["snapshot_identity"],
            {
                "producer_verb",
                "phase",
                "type",
                "payload_artifact_name",
            },
        )
        if any(type(value) is not str for value in identity.values()):
            raise RecordAdmissionError(
                "io_or_format_error", 4, "producer snapshot identity fields must be strings"
            )
        executions = producer_object(
            snapshot["execution_identities"], {"requested_execution", "resolved_execution"}
        )
        for name, execution in executions.items():
            fields = producer_object(execution, set(report[name]))
            if any(type(value) is not str for value in fields.values()):
                raise RecordAdmissionError(
                    "io_or_format_error", 4, "producer snapshot execution fields must be strings"
                )
    return cast(list[dict[str, Any]], snapshots)


@dataclass(frozen=True, slots=True, kw_only=True)
class CacheSnapshotProducerFields:
    """Supplied producer record fields, without source/runtime attestation."""

    consumed_versions: ConsumedVersions
    producer_identity: dict[str, object]


def cache_snapshot_projection(
    snapshot: dict[str, Any],
    producer_fields: CacheSnapshotProducerFields,
    input_identity: dict[str, str],
    execution: dict[str, Any],
    payload_inventory_identity: dict[str, object],
) -> dict[str, Any]:
    """Shape engine-supplied snapshot facts; never obtain or admit those facts."""

    return {
        **producer_fields.consumed_versions.document(),
        "configuration_sha256": snapshot.get("configuration_sha256"),
        "parameter_inventory_sha256": snapshot.get("parameter_inventory_sha256"),
        "parameter_generation_id": snapshot.get("parameter_generation_id"),
        "parameter_fingerprint_sha256": snapshot.get("parameter_fingerprint_sha256"),
        "optimizer_state_identity": None,
        "prng_identity": None,
        "input_artifact_identities": [input_identity],
        "target_artifact_identity": None,
        "execution_identities": execution,
        "producer_identity": producer_fields.producer_identity,
        "snapshot_identity": {
            "producer_verb": "forward",
            "phase": "forward",
            "type": "activation_cache_v1",
            "payload_artifact_name": "activation_cache",
        },
        "payload_inventory_identity": payload_inventory_identity,
    }


def producer_document(payload: bytes) -> dict[str, Any]:
    """Apply artifact-identity policy to the shared reader's immutable report value."""
    try:
        report = deserialize_report(payload)
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        raise RecordAdmissionError("io_or_format_error", 4, str(error)) from error
    # Project the already-validated immutable DTO through its own wire writer. protocol consumer
    # consumers apply their route-specific authority, never a second report grammar.
    document = cast(dict[str, Any], json.loads(serialize_report(report)))
    if document["contract_id"] != _PROTOCOL_CONTRACT:
        raise RecordAdmissionError(
            "io_or_format_error", 4, "unsupported persisted producer report version"
        )
    if not report.request_id or not _DIGEST.fullmatch(report.request_sha256):
        raise RecordAdmissionError(
            "io_or_format_error", 4, "producer request identity is malformed"
        )
    for artifacts in (report.inputs, report.outputs):
        if len({item.name for item in artifacts}) != len(artifacts):
            raise RecordAdmissionError(
                "io_or_format_error", 4, "producer artifact roles are repeated"
            )
        for item in artifacts:
            if (
                not all((item.name, item.path, item.contract_id, item.media_type))
                or not _DIGEST.fullmatch(item.sha256)
                or not _COUNT.fullmatch(item.byte_count)
            ):
                raise RecordAdmissionError(
                    "io_or_format_error", 4, "producer artifact identity is malformed"
                )
    producer_object(
        document["provenance"],
        {
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        },
    )
    validate_provenance_shape(document)
    return document


def cache_producer_document(payload: bytes) -> dict[str, Any]:
    document = producer_document(payload)
    snapshots = producer_snapshots(document)
    if len(snapshots) != 1:
        raise RecordAdmissionError(
            "io_or_format_error", 4, "forward report requires exactly one native cache snapshot"
        )
    return document


def cache_producer_records(
    request: ParsedRequest, document: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, RequestArtifactReference], dict[str, Any]]:
    """Join authenticated original-forward cache records, not engine live state."""
    inputs, outputs = (
        {item["name"]: RequestArtifactReference(**item) for item in document[name]}
        for name in ("inputs", "outputs")
    )
    provenance = document["provenance"]
    if (
        document["status"] != "success"
        or type(document["exit_code"]) is not int
        or document["exit_code"] != 0
        or any(document[name] is not None for name in ("error", "refusal", "capabilities"))
    ):
        raise RecordAdmissionError(
            "io_or_format_error", 4, "cache producer report is not a successful operation"
        )
    if (
        document["verb"] != "forward"
        or provenance["train_steps"] != []
        or any(
            provenance[name] is not None
            for name in ("selftest", "update_evidence", "source_state_configuration_sha256")
        )
    ):
        raise invalid("cache authority requires its successful original forward report")
    if (
        set(inputs) - {"parameter_state_report", "last_reset_event"}
        not in ({"parameters", "input"}, {"parameters", "input", "target"})
        or set(outputs)
        not in ({"output", "activation_cache"}, {"output", "loss", "activation_cache"})
        or ("target" in inputs) != ("loss" in outputs)
    ):
        raise RecordAdmissionError(
            "io_or_format_error", 4, "cache producer artifact roles differ from its route"
        )
    if "last_reset_event" in inputs and "parameter_state_report" not in inputs:
        raise invalid("forward producer last_reset_event requires parameter_state_report")
    for artifact in (*inputs.values(), *outputs.values()):
        expected_format = (
            (PROTOCOL_CONTRACT, "application/json")
            if artifact.name in ("parameter_state_report", "last_reset_event")
            else (TENSORPACK_CONTRACT, TENSORPACK_MEDIA_TYPE)
        )
        if (artifact.contract_id, artifact.media_type) != expected_format:
            raise invalid("forward producer tensor role has the wrong format")
    source = {item.name: item for item in request.inputs}
    if content_identity(outputs["activation_cache"]) != content_identity(
        source["activation_cache"]
    ):
        raise invalid("cache bytes are not the original producer output")
    return document, inputs, provenance["snapshots"][0]


def match_state_outputs(
    produced_references: tuple[RequestArtifactReference, ...],
    references: dict[str, RequestArtifactReference],
    roles: tuple[str, ...],
) -> None:
    outputs = {item.name: item for item in produced_references}
    for role in roles:
        produced = outputs["next_" + role]
        if content_identity(replace(produced, name=role)) != content_identity(references[role]):
            raise invalid("producer next-state output differs from supplied current artifact")


def require_snapshot_fingerprints(
    snapshots: list[dict[str, Any]], current_generation: str, current_fingerprint: str
) -> None:
    for snapshot in snapshots:
        generation = require_digest(snapshot.get("parameter_generation_id"))
        fingerprint = require_digest(snapshot.get("parameter_fingerprint_sha256"))
        # Only the same-generation wire assertion joins a caller-authenticated current image.
        if generation == current_generation and fingerprint != current_fingerprint:
            raise invalid("producer snapshot fingerprint differs from current parameter bytes")


def require_cache_snapshot_join(
    snapshot: dict[str, Any],
    expected: dict[str, Any],
    report: dict[str, Any],
    execution: dict[str, Any],
) -> None:
    if rfc8785.dumps(snapshot) != rfc8785.dumps(expected) or any(
        report[name] != value for name, value in execution.items()
    ):
        raise invalid(
            "cache snapshot is stale or belongs to another producer, build, route or payload"
        )


__all__ = [
    "CacheSnapshotProducerFields",
    "cache_producer_document",
    "cache_producer_records",
    "cache_snapshot_projection",
    "match_state_outputs",
    "producer_document",
    "producer_snapshots",
    "require_cache_snapshot_join",
    "require_snapshot_fingerprints",
]
