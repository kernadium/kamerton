"""Shared first-wire identity and strict canonical-JSON decode helpers for TOL-001 artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, Never, cast, final

import rfc8785

from ..configuration.json_fields import (
    CanonicalPayloadAuthSpec,
    authenticate_canonical_payload,
    reject_duplicate_json_keys,
)
from ..errors import CanonicalReferenceError

TOLERANCE_CONTRACT_ID: Final = "kamerton:tolerance:1.0"
GRAPH_PHASE_TOLERANCE_KIND: Final = "graph_phase_tolerance_v1"
OPTIMIZER_APPLY_TOLERANCE_KIND: Final = "optimizer_apply_tolerance_v1"
ELEMENTARY_ENVELOPE_CATALOG_KIND: Final = "elementary_envelope_catalog_v1"
_WRAPPER_FIELDS: Final = frozenset({"artifact_kind", "contract_id", "payload"})
_JSON_SAFE_INTEGER_MAXIMUM: Final = (1 << 53) - 1

type ToleranceArtifactKind = Literal[
    "elementary_envelope_catalog_v1",
    "graph_phase_tolerance_v1",
    "optimizer_apply_tolerance_v1",
]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ToleranceJsonCodecSpec:
    """Role labels and integer hook for authenticating and decoding one TOL-001 JSON artifact."""

    role: str
    payload_role: str
    utf8_role: str
    field_role: str
    bytes_role: str
    invalid_json_message: str
    parse_int: Callable[[str], object] | None = None


def canonical_tolerance_bytes(value: object, *, role: str) -> bytes:
    """Encode one validated tolerance JSON object as canonical RFC 8785 bytes."""

    try:
        return rfc8785.dumps(cast(Any, value))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError(f"{role} cannot be represented as RFC 8785 JSON") from error


def tolerance_payload_sha256(payload: bytes, *, payload_role: str) -> str:
    """Return the lowercase SHA-256 of exact tolerance artifact bytes."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError(f"{payload_role} must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


def decode_canonical_tolerance_json(
    payload: bytes,
    expected_byte_count: int,
    expected_sha256: str,
    spec: ToleranceJsonCodecSpec,
) -> object:
    """Authenticate, strictly decode, and RFC-8785 round-trip one tolerance JSON payload."""

    authenticate_canonical_payload(
        payload,
        expected_byte_count,
        expected_sha256,
        CanonicalPayloadAuthSpec(
            role=spec.role,
            payload_role=spec.payload_role,
            bom_role=spec.utf8_role,
            count_label="expected byte count",
            digest_label="expected digest",
        ),
    )
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise CanonicalReferenceError(f"{spec.utf8_role} must be strict UTF-8") from error

    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        return reject_duplicate_json_keys(
            pairs, message_prefix=f"duplicate {spec.field_role} field"
        )

    def reject_nonfinite(value: str) -> Never:
        raise CanonicalReferenceError(f"non-finite {spec.field_role} number: {value}")

    try:
        if spec.parse_int is None:
            decoded: object = json.loads(
                text,
                object_pairs_hook=reject_duplicates,
                parse_constant=reject_nonfinite,
            )
        else:
            decoded = json.loads(
                text,
                object_pairs_hook=reject_duplicates,
                parse_int=spec.parse_int,
                parse_constant=reject_nonfinite,
            )
    except json.JSONDecodeError as error:
        raise CanonicalReferenceError(spec.invalid_json_message) from error
    if canonical_tolerance_bytes(decoded, role=spec.utf8_role) != payload:
        raise CanonicalReferenceError(f"{spec.bytes_role} bytes must be canonical RFC 8785 JSON")
    return decoded


def _parse_tolerance_json_integer(value: str) -> int | float:
    """Retain integers unless RFC 8785 emitted a wide integral binary64 value."""

    parsed = int(value)
    if -_JSON_SAFE_INTEGER_MAXIMUM <= parsed <= _JSON_SAFE_INTEGER_MAXIMUM:
        return parsed
    return float(value)


def wrap_tolerance_payload(
    artifact_kind: ToleranceArtifactKind, payload: dict[str, object]
) -> dict[str, object]:
    """Wrap one typed payload in the sole approved tolerance family."""

    if artifact_kind not in (
        ELEMENTARY_ENVELOPE_CATALOG_KIND,
        GRAPH_PHASE_TOLERANCE_KIND,
        OPTIMIZER_APPLY_TOLERANCE_KIND,
    ):
        raise CanonicalReferenceError("tolerance artifact_kind is unsupported")
    if type(payload) is not dict:
        raise CanonicalReferenceError("tolerance payload must be one exact object")
    return {
        "artifact_kind": artifact_kind,
        "contract_id": TOLERANCE_CONTRACT_ID,
        "payload": payload,
    }


def unwrap_tolerance_payload(
    value: object, expected_kind: ToleranceArtifactKind
) -> dict[str, object]:
    """Dispatch a closed tolerance wrapper before interpreting family fields."""

    if type(value) is not dict or frozenset(value) != _WRAPPER_FIELDS:
        raise CanonicalReferenceError("tolerance wrapper fields are incomplete or unknown")
    document = cast(dict[str, object], value)
    if document["contract_id"] != TOLERANCE_CONTRACT_ID:
        raise CanonicalReferenceError("tolerance contract_id is unsupported")
    if document["artifact_kind"] != expected_kind:
        raise CanonicalReferenceError("tolerance artifact_kind is unsupported")
    payload = document["payload"]
    if type(payload) is not dict:
        raise CanonicalReferenceError("tolerance payload must be one exact object")
    return cast(dict[str, object], payload)


__all__ = [
    "ELEMENTARY_ENVELOPE_CATALOG_KIND",
    "GRAPH_PHASE_TOLERANCE_KIND",
    "OPTIMIZER_APPLY_TOLERANCE_KIND",
    "TOLERANCE_CONTRACT_ID",
    "ToleranceJsonCodecSpec",
    "canonical_tolerance_bytes",
    "decode_canonical_tolerance_json",
    "tolerance_payload_sha256",
    "unwrap_tolerance_payload",
    "wrap_tolerance_payload",
]
