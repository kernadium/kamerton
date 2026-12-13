"""Wire-answer and evidence-reference validation; capability decisions remain engine-owned."""

import hashlib
import hmac
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

type CapabilityValue = bool | Literal["not_claimed"]


@dataclass(frozen=True, slots=True, kw_only=True)
class CapabilityEvidenceDescriptor:
    """Published evidence artifact metadata bound into PROTOCOL-001 evidence references."""

    path: str
    media_type: str
    byte_count: str
    sha256: str
    producer_argv: tuple[str, ...]
    producer_identity_sha256: str

    @classmethod
    def for_payload(
        cls,
        *,
        path: str,
        payload: bytes,
        producer_argv: tuple[str, ...],
        producer_identity_sha256: str,
        media_type: str = "application/json",
    ) -> CapabilityEvidenceDescriptor:
        return cls(
            path=path,
            media_type=media_type,
            byte_count=str(len(payload)),
            sha256=hashlib.sha256(payload).hexdigest(),
            producer_argv=producer_argv,
            producer_identity_sha256=producer_identity_sha256,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CapabilityPredicateBinding:
    """Compile-target predicate binding attached to a compile_target evidence reference."""

    predicate_id: str
    predicate_value: object


@dataclass(frozen=True, slots=True, kw_only=True)
class CapabilityEvidenceExpectation:
    """Optional size, checksum, and device-key expectations for one canonical evidence payload."""

    byte_count: int | None = None
    sha256: str | None = None
    device_key: Mapping[str, object] | None = None


def require_canonical_evidence_document(
    payload: bytes,
    *,
    canonical_encode: Callable[[Any], bytes],
    expected: CapabilityEvidenceExpectation | None = None,
    error_type: type[ValueError] = ValueError,
) -> dict[str, Any]:
    """Authenticate canonical RFC-8785 JSON, size, checksum, and optional device key."""
    if type(payload) is not bytes:
        raise error_type("capability evidence payload must be exact bytes")
    if (
        expected is not None
        and expected.byte_count is not None
        and len(payload) != expected.byte_count
    ):
        raise error_type("capability evidence byte count differs from its published artifact")
    if (
        expected is not None
        and expected.sha256 is not None
        and not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected.sha256)
    ):
        raise error_type("capability evidence sha256 differs from its published artifact")
    try:
        document = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, ValueError) as error:
        raise error_type("capability evidence payload must be canonical object bytes") from error
    if type(document) is not dict or canonical_encode(document) != payload:
        raise error_type("capability evidence payload must be canonical object bytes")
    if (
        expected is not None
        and expected.device_key is not None
        and document.get("device_key") != dict(expected.device_key)
    ):
        raise error_type("capability evidence device key differs from the expected route device")
    return cast(dict[str, Any], document)


def _base_evidence_reference(
    *,
    provenance_class: str,
    artifact: CapabilityEvidenceDescriptor,
    pointer: str,
) -> dict[str, object]:
    return {
        "provenance_class": provenance_class,
        "evidence_path": artifact.path,
        "evidence_media_type": artifact.media_type,
        "evidence_byte_count": artifact.byte_count,
        "evidence_sha256": artifact.sha256,
        "evidence_json_pointer": pointer,
        "producer_argv": list(artifact.producer_argv),
        "producer_exit_code": 0,
        "producer_identity_sha256": artifact.producer_identity_sha256,
    }


def runtime_query_evidence_reference(
    *,
    artifact: CapabilityEvidenceDescriptor,
    pointer: str,
    query_id: str,
    executed_device_identity: Mapping[str, object],
) -> dict[str, object]:
    """Build one PROTOCOL-001 runtime_query evidence reference over an authenticated artifact."""
    return {
        **_base_evidence_reference(
            provenance_class="runtime_query",
            artifact=artifact,
            pointer=pointer,
        ),
        "query_id": query_id,
        "executed_device_identity": dict(executed_device_identity),
    }


def compile_target_evidence_reference(
    *,
    artifact: CapabilityEvidenceDescriptor,
    pointer: str,
    target_identity: object,
    predicate: CapabilityPredicateBinding,
) -> dict[str, object]:
    """Build one PROTOCOL-001 compile_target evidence reference over an authenticated artifact."""
    return {
        **_base_evidence_reference(
            provenance_class="compile_target",
            artifact=artifact,
            pointer=pointer,
        ),
        "target_identity": target_identity,
        "capability_predicate": {
            "predicate_id": predicate.predicate_id,
            "predicate_value": predicate.predicate_value,
        },
    }


def _iter_fact_slot_references(
    slot: object, error_type: type[ValueError]
) -> Iterator[Mapping[str, object]]:
    if not isinstance(slot, Mapping):
        raise error_type("capability fact slot must be an object")
    slot_state = slot.get("slot_state")
    if slot_state == "reported":
        reference = slot.get("provenance")
        if not isinstance(reference, Mapping):
            raise error_type("reported capability fact slot requires an evidence reference")
        yield reference
    elif slot_state == "not_exposed":
        reference = slot.get("non_exposure_evidence")
        if not isinstance(reference, Mapping):
            raise error_type("not_exposed capability fact slot requires an evidence reference")
        yield reference
    elif slot_state == "not_applicable":
        if slot.get("provenance") is not None or slot.get("non_exposure_evidence") is not None:
            raise error_type("not_applicable capability fact slot forbids evidence references")
    else:
        raise error_type("capability fact slot has an unsupported state")


def _iter_predicate_row_references(
    rows: object, error_type: type[ValueError]
) -> Iterator[Mapping[str, object]]:
    if not isinstance(rows, (list, tuple)):
        raise error_type("capability predicate_rows must be a sequence of objects")
    for row in rows:
        if not isinstance(row, Mapping):
            raise error_type("capability predicate row must be an object")
        if "evidence_reference" not in row:
            raise error_type("capability predicate row is missing evidence_reference")
        reference = row["evidence_reference"]
        value = row.get("predicate_value")
        if reference is None:
            missing_proof = row.get("missing_proof")
            if (
                value != "not_claimed"
                or type(missing_proof) is not str
                or not missing_proof.strip()
            ):
                raise error_type(
                    "null capability evidence_reference requires not_claimed and missing_proof"
                )
            continue
        if value == "not_claimed" or "missing_proof" in row:
            raise error_type(
                "claimed capability evidence_reference forbids not_claimed or missing_proof"
            )
        if "predicate_value" in row and type(value) is not bool:
            raise error_type("claimed capability predicate row requires a boolean value")
        if not isinstance(reference, Mapping):
            raise error_type("capability predicate evidence_reference must be an object")
        yield reference


def _iter_topology_references(
    topology: object, error_type: type[ValueError]
) -> Iterator[Mapping[str, object]]:
    if not isinstance(topology, Mapping):
        raise error_type("capability device topology must be an object")
    for key, slot in topology.items():
        if key == "cache_hierarchy":
            if not isinstance(slot, Mapping):
                raise error_type("capability cache_hierarchy must be an object")
            for level in slot.values():
                if not isinstance(level, Mapping):
                    raise error_type("capability cache_hierarchy level must be an object")
                for level_slot in level.values():
                    yield from _iter_fact_slot_references(level_slot, error_type)
        else:
            yield from _iter_fact_slot_references(slot, error_type)


def _iter_device_row_references(
    rows: object, error_type: type[ValueError]
) -> Iterator[Mapping[str, object]]:
    if not isinstance(rows, (list, tuple)):
        raise error_type("capability device_rows must be a sequence of objects")
    for device_row in rows:
        if not isinstance(device_row, Mapping):
            raise error_type("capability device row must be an object")
        if "topology" in device_row:
            yield from _iter_topology_references(device_row["topology"], error_type)
        if "instruction_routes" in device_row:
            routes = device_row["instruction_routes"]
            if not isinstance(routes, (list, tuple)):
                raise error_type("capability instruction_routes must be a sequence of objects")
            for route in routes:
                if not isinstance(route, Mapping):
                    raise error_type("capability instruction route must be an object")
                if "native_matrix_tile_shapes" in route:
                    yield from _iter_fact_slot_references(
                        route["native_matrix_tile_shapes"], error_type
                    )


def _iter_declared_evidence_references(
    capabilities: Mapping[str, object], error_type: type[ValueError]
) -> Iterator[Mapping[str, object]]:
    if "predicate_rows" in capabilities:
        yield from _iter_predicate_row_references(capabilities["predicate_rows"], error_type)
    if "device_rows" in capabilities:
        yield from _iter_device_row_references(capabilities["device_rows"], error_type)


def _require_reference_matches_artifact(
    reference: Mapping[str, object],
    *,
    expected_byte_count: str,
    expected_sha256: str,
    expected_device: dict[str, object],
    error_type: type[ValueError],
) -> None:
    byte_count = reference.get("evidence_byte_count")
    if type(byte_count) is not str or byte_count != expected_byte_count:
        raise error_type("capability evidence byte count differs from its published artifact")
    digest = reference.get("evidence_sha256")
    if type(digest) is not str or not hmac.compare_digest(digest, expected_sha256):
        raise error_type("capability evidence sha256 differs from its published artifact")
    provenance_class = reference.get("provenance_class")
    if provenance_class == "runtime_query":
        if reference.get("executed_device_identity") != expected_device:
            raise error_type(
                "capability evidence device key differs from the expected route device"
            )
    elif provenance_class == "compile_target":
        if "target_identity" not in reference or reference.get(
            "target_identity"
        ) != expected_device.get("target_identity"):
            raise error_type(
                "capability evidence device key differs from the expected route device"
            )
    else:
        raise error_type("capability evidence reference requires a supported provenance_class")


def require_matching_evidence_references(
    capabilities: Mapping[str, object],
    payload: bytes,
    *,
    canonical_encode: Callable[[Any], bytes],
    expected_device_key: Mapping[str, object],
    error_type: type[ValueError] = ValueError,
) -> dict[str, Any]:
    """Verify canonical evidence bytes and every declared reference checksum, size, and device."""
    expected_device = dict(expected_device_key)
    document = require_canonical_evidence_document(
        payload,
        canonical_encode=canonical_encode,
        expected=CapabilityEvidenceExpectation(device_key=expected_device),
        error_type=error_type,
    )
    expected_size = str(len(payload))
    expected_sha256 = hashlib.sha256(payload).hexdigest()
    found = False
    for reference in _iter_declared_evidence_references(capabilities, error_type):
        found = True
        _require_reference_matches_artifact(
            reference,
            expected_byte_count=expected_size,
            expected_sha256=expected_sha256,
            expected_device=expected_device,
            error_type=error_type,
        )
    if not found:
        raise error_type("capability projection contains no authenticated evidence references")
    return document


def predicate_answer_fields(
    value: CapabilityValue, evidence: dict[str, object] | None, missing_proof: str | None = None
) -> dict[str, object]:
    """Keep proof-bearing booleans distinct from explicitly proof-missing dtype answers."""
    fields: dict[str, object] = {"predicate_value": value, "evidence_reference": evidence}
    if missing_proof is not None:
        fields["missing_proof"] = missing_proof
    validate_predicate_answer(fields, dtype_answer=True)
    return fields


def validate_predicate_answer(row: Mapping[str, object], *, dtype_answer: bool) -> None:
    """Validate representation, never infer support, negative scope or instruction use."""
    value = row.get("predicate_value")
    if type(value) is str and value == "not_claimed" and dtype_answer:
        missing = row.get("missing_proof")
        if (
            "evidence_reference" not in row
            or row["evidence_reference"] is not None
            or type(missing) is not str
            or not missing.strip()
        ):
            raise ValueError("not_claimed requires missing_proof and null evidence_reference")
    elif type(value) is bool:
        if type(row.get("evidence_reference")) is not dict or "missing_proof" in row:
            raise ValueError("boolean capability answer requires proof and forbids missing_proof")
    else:
        raise ValueError("capability answer must be boolean or a dtype not_claimed value")
