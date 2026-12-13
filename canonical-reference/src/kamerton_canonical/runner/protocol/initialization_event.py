"""Authenticated initialization-lineage event carried by the existing golden family."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Final, Never, cast, final

import rfc8785

from ...configuration.json_fields import (
    CanonicalPayloadAuthSpec,
    authenticate_canonical_payload,
    reject_duplicate_json_keys,
)
from ...errors import CanonicalReferenceError

GOLDEN_CONTRACT_ID: Final = "kamerton:golden:1.0"
INITIALIZATION_EVENT_ARTIFACT_KIND: Final = "initialization_event_v1"
_EVENT_FIELDS: Final = frozenset(
    {
        "artifact_kind",
        "configuration_sha256",
        "contract_id",
        "generation_identity_sha256",
        "initial_optimizer_state_tensorpack_sha256",
        "initial_weights_sha256",
        "parameter_generation_id",
        "parameter_seed",
    }
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_PARAMETER_SEED = re.compile(r"0x[0-9a-f]{16}\Z", flags=re.ASCII)
_MAXIMUM_PARAMETER_SEED: Final = (1 << 64) - 1


def _require_sha256(value: object, role: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be a lowercase SHA-256")
    return value


def _require_parameter_seed(value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAXIMUM_PARAMETER_SEED:
        raise CanonicalReferenceError(
            "parameter_seed must be an unsigned 64-bit non-boolean integer"
        )
    return value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class InitializationEvent:
    """Bind the immutable root of one parameter and neuron reset lineage."""

    configuration_sha256: str
    parameter_seed: int
    initial_weights_sha256: str
    initial_optimizer_state_tensorpack_sha256: str
    parameter_generation_id: str
    generation_identity_sha256: str

    def __post_init__(self) -> None:
        _require_sha256(self.configuration_sha256, "configuration_sha256")
        _require_parameter_seed(self.parameter_seed)
        _require_sha256(self.initial_weights_sha256, "initial_weights_sha256")
        _require_sha256(
            self.initial_optimizer_state_tensorpack_sha256,
            "initial_optimizer_state_tensorpack_sha256",
        )
        _require_sha256(self.parameter_generation_id, "parameter_generation_id")
        _require_sha256(self.generation_identity_sha256, "generation_identity_sha256")


def _event_document(value: InitializationEvent) -> dict[str, object]:
    return {
        "artifact_kind": INITIALIZATION_EVENT_ARTIFACT_KIND,
        "configuration_sha256": value.configuration_sha256,
        "contract_id": GOLDEN_CONTRACT_ID,
        "generation_identity_sha256": value.generation_identity_sha256,
        "initial_optimizer_state_tensorpack_sha256": (
            value.initial_optimizer_state_tensorpack_sha256
        ),
        "initial_weights_sha256": value.initial_weights_sha256,
        "parameter_generation_id": value.parameter_generation_id,
        "parameter_seed": f"0x{value.parameter_seed:016x}",
    }


def _canonical_bytes(value: object) -> bytes:
    try:
        return rfc8785.dumps(cast(Any, value))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError(
            "initialization event cannot be represented as RFC 8785 JSON"
        ) from error


def encode_initialization_event(value: InitializationEvent) -> bytes:
    """Encode one exact current initialization event as canonical RFC 8785 bytes."""

    if type(value) is not InitializationEvent:
        raise CanonicalReferenceError("initialization event must use its exact type")
    return _canonical_bytes(_event_document(value))


def initialization_event_sha256(payload: bytes) -> str:
    """Return the lowercase SHA-256 identity of exact initialization-event bytes."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError("initialization event payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


_INITIALIZATION_EVENT_AUTH_SPEC: Final = CanonicalPayloadAuthSpec(
    role="initialization event",
    count_qualifier="nonnegative non-boolean integer",
)


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    return reject_duplicate_json_keys(pairs, message_prefix="duplicate initialization event field")


def _reject_nonfinite(value: str) -> Never:
    raise CanonicalReferenceError(f"non-finite initialization event number: {value}")


def _parse_parameter_seed(value: object) -> int:
    if type(value) is not str or _PARAMETER_SEED.fullmatch(value) is None:
        raise CanonicalReferenceError("parameter_seed must be 0x plus 16 lowercase hex digits")
    return int(value[2:], 16)


def _decode_document(payload: bytes) -> dict[str, object]:
    try:
        decoded = cast(
            object,
            json.loads(
                payload.decode("utf-8", errors="strict"),
                object_pairs_hook=_object_without_duplicates,
                parse_constant=_reject_nonfinite,
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise CanonicalReferenceError("initialization event must be strict UTF-8 JSON") from error
    if type(decoded) is not dict:
        raise CanonicalReferenceError("initialization event must be one JSON object")
    document = cast(dict[str, object], decoded)
    if _canonical_bytes(document) != payload:
        raise CanonicalReferenceError("initialization event bytes must be canonical RFC 8785 JSON")
    return document


def _authenticate(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> None:
    authenticate_canonical_payload(
        payload,
        expected_byte_count,
        expected_sha256,
        _INITIALIZATION_EVENT_AUTH_SPEC,
    )


def decode_initialization_event(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> InitializationEvent:
    """Authenticate and strictly decode the one supported initialization-event artifact."""

    _authenticate(
        payload,
        expected_byte_count=expected_byte_count,
        expected_sha256=expected_sha256,
    )
    document = _decode_document(payload)
    if document.get("contract_id") != GOLDEN_CONTRACT_ID:
        raise CanonicalReferenceError("initialization event golden contract_id is unsupported")
    if frozenset(document) != _EVENT_FIELDS:
        raise CanonicalReferenceError("initialization event fields are incomplete or unknown")
    if document["artifact_kind"] != INITIALIZATION_EVENT_ARTIFACT_KIND:
        raise CanonicalReferenceError("initialization event artifact_kind is unsupported")
    event = InitializationEvent(
        configuration_sha256=_require_sha256(
            document["configuration_sha256"], "configuration_sha256"
        ),
        parameter_seed=_parse_parameter_seed(document["parameter_seed"]),
        initial_weights_sha256=_require_sha256(
            document["initial_weights_sha256"], "initial_weights_sha256"
        ),
        initial_optimizer_state_tensorpack_sha256=_require_sha256(
            document["initial_optimizer_state_tensorpack_sha256"],
            "initial_optimizer_state_tensorpack_sha256",
        ),
        parameter_generation_id=_require_sha256(
            document["parameter_generation_id"], "parameter_generation_id"
        ),
        generation_identity_sha256=_require_sha256(
            document["generation_identity_sha256"], "generation_identity_sha256"
        ),
    )
    if encode_initialization_event(event) != payload:
        raise CanonicalReferenceError("initialization event bytes disagree with typed values")
    return event


__all__ = [
    "GOLDEN_CONTRACT_ID",
    "INITIALIZATION_EVENT_ARTIFACT_KIND",
    "InitializationEvent",
    "decode_initialization_event",
    "encode_initialization_event",
    "initialization_event_sha256",
]
