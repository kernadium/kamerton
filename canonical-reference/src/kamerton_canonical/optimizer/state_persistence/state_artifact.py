"""Closed outer identity for one authenticated OPT-STATE-001 snapshot."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Never, cast, final

import rfc8785

from ...configuration import (
    OptimizerStateCompatibility,
    OptimizerVariant,
    optimizer_state_compatibility_document,
    optimizer_state_compatibility_from_document,
    optimizer_state_compatibility_sha256,
)
from ...configuration.json_fields import reject_duplicate_json_keys
from ...errors import CanonicalReferenceError

OPTIMIZER_STATE_CONTRACT_ID: Final = "kamerton:optimizer_state:1.0"
MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT: Final = 1404
# Contract: exact per-variant descriptor maxima, each attained by its maximal-descriptor
# known answer. Changing one changes the persisted descriptors that variant admits.
DESCRIPTOR_LIMIT_BY_VARIANT: Final[Mapping[str, int]] = MappingProxyType(
    {
        "adamw32": MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
        "hybrid_blockwise_adamw8bit": MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
        "muon_hybrid32": 1487,
        "muon_hybrid_blockwise8bit": 1515,
    }
)


def registered_descriptor_maximum(limits: Mapping[str, int]) -> int:
    """Return the largest registered exact descriptor maximum: the common read cap.

    Derived: the variant-dispatch bounded-load contract lets a common initial buffer use
    only the largest registered exact descriptor maximum. The selected
    variant's own limit still applies after dispatch, so a larger registered maximum widens only
    this first buffer.
    """
    return max(limits.values())


MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT: Final = registered_descriptor_maximum(
    DESCRIPTOR_LIMIT_BY_VARIANT
)
_MAXIMUM_U64: Final = (1 << 64) - 1
_FIELDS: Final = frozenset(
    {
        "configuration_sha256",
        "contract_id",
        "optimizer_state_compatibility",
        "optimizer_state_compatibility_sha256",
        "optimizer_variant",
        "parameter_generation_id",
        "neuron_reset_generation_ledger",
        "state_tensorpack",
    }
)
_PAYLOAD_FIELDS: Final = frozenset({"byte_count", "sha256"})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def optimizer_state_descriptor_limit(variant: object) -> int:
    """Dispatch exact variant limits; the common input buffer is not acceptance."""
    if type(variant) is not str or variant not in DESCRIPTOR_LIMIT_BY_VARIANT:
        raise CanonicalReferenceError("optimizer_variant is outside OPT-STATE-001")
    return DESCRIPTOR_LIMIT_BY_VARIANT[variant]


def _require_sha256(value: object, role: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be lowercase SHA-256")
    return value


def _require_positive_count(value: object, role: str) -> int:
    if type(value) is not int or not 1 <= value <= _MAXIMUM_U64:
        raise CanonicalReferenceError(f"{role} must be a positive non-boolean unsigned-u64 integer")
    return value


def _parse_positive_count(value: object, role: str) -> int:
    if (
        type(value) is not str
        or not value.isascii()
        or not value.isdecimal()
        or value.startswith("0")
    ):
        raise CanonicalReferenceError(f"{role} must be a positive canonical decimal string")
    return _require_positive_count(int(value), role)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PayloadIdentity:
    """Bind one nonempty contained payload without duplicating its bytes."""

    byte_count: int
    sha256: str

    def __post_init__(self) -> None:
        _require_positive_count(self.byte_count, "payload byte_count")
        _require_sha256(self.sha256, "payload")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateArtifact:
    """Authenticate the outer tag and both physical components of optimizer state."""

    configuration_sha256: str
    optimizer_state_compatibility: OptimizerStateCompatibility
    optimizer_state_compatibility_sha256: str
    optimizer_variant: OptimizerVariant
    parameter_generation_id: str
    state_tensorpack: PayloadIdentity
    neuron_reset_generation_ledger: PayloadIdentity

    def __post_init__(self) -> None:
        _require_sha256(self.configuration_sha256, "configuration")
        if type(self.optimizer_state_compatibility) is not OptimizerStateCompatibility:
            raise CanonicalReferenceError(
                "optimizer_state_compatibility must use its exact record type"
            )
        checked_compatibility_sha256 = _require_sha256(
            self.optimizer_state_compatibility_sha256,
            "optimizer_state_compatibility",
        )
        if not hmac.compare_digest(
            optimizer_state_compatibility_sha256(self.optimizer_state_compatibility),
            checked_compatibility_sha256,
        ):
            raise CanonicalReferenceError(
                "optimizer_state_compatibility SHA-256 disagrees with its record"
            )
        optimizer_state_descriptor_limit(self.optimizer_variant)
        if self.optimizer_state_compatibility.optimizer_variant != self.optimizer_variant:
            raise CanonicalReferenceError(
                "optimizer_variant disagrees with optimizer_state_compatibility"
            )
        _require_sha256(self.parameter_generation_id, "parameter_generation_id")
        if type(self.state_tensorpack) is not PayloadIdentity:
            raise CanonicalReferenceError("state_tensorpack must use its exact payload identity")
        if type(self.neuron_reset_generation_ledger) is not PayloadIdentity:
            raise CanonicalReferenceError(
                "neuron_reset_generation_ledger must use its exact payload identity"
            )


def payload_identity(payload: bytes) -> PayloadIdentity:
    """Derive the exact identity of one nonempty immutable contained payload."""

    if type(payload) is not bytes or not payload:
        raise CanonicalReferenceError("contained payload must be nonempty exact bytes")
    return PayloadIdentity(byte_count=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def _payload_document(value: PayloadIdentity) -> dict[str, object]:
    return {"byte_count": str(value.byte_count), "sha256": value.sha256}


def _document(value: OptimizerStateArtifact) -> dict[str, object]:
    return {
        "configuration_sha256": value.configuration_sha256,
        "contract_id": OPTIMIZER_STATE_CONTRACT_ID,
        "optimizer_state_compatibility": optimizer_state_compatibility_document(
            value.optimizer_state_compatibility
        ),
        "optimizer_state_compatibility_sha256": (value.optimizer_state_compatibility_sha256),
        "optimizer_variant": value.optimizer_variant,
        "parameter_generation_id": value.parameter_generation_id,
        "neuron_reset_generation_ledger": _payload_document(value.neuron_reset_generation_ledger),
        "state_tensorpack": _payload_document(value.state_tensorpack),
    }


def _canonical_bytes(value: object) -> bytes:
    try:
        return rfc8785.dumps(cast(Any, value))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError(
            "optimizer state artifact cannot be represented as RFC 8785 JSON"
        ) from error


def encode_optimizer_state_artifact(value: OptimizerStateArtifact) -> bytes:
    """Encode one exact current optimizer-state descriptor without numeric duplication."""

    if type(value) is not OptimizerStateArtifact:
        raise CanonicalReferenceError("optimizer state artifact must use its exact type")
    payload = _canonical_bytes(_document(value))
    if len(payload) > optimizer_state_descriptor_limit(value.optimizer_variant):
        raise CanonicalReferenceError("optimizer state artifact exceeds its fixed metadata limit")
    return payload


def optimizer_state_artifact_sha256(payload: bytes) -> str:
    """Return the lowercase SHA-256 identity of exact descriptor bytes."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError("optimizer state artifact payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    return reject_duplicate_json_keys(
        pairs, message_prefix="duplicate optimizer state artifact field"
    )


def _reject_nonfinite(value: str) -> Never:
    raise CanonicalReferenceError(f"non-finite optimizer state artifact number: {value}")


def _closed(value: object, fields: frozenset[str], role: str) -> dict[str, object]:
    if type(value) is not dict or frozenset(value) != fields:
        raise CanonicalReferenceError(f"{role} fields are incomplete or unknown")
    return cast(dict[str, object], value)


def _payload_from_document(value: object, role: str) -> PayloadIdentity:
    document = _closed(value, _PAYLOAD_FIELDS, role)
    return PayloadIdentity(
        byte_count=_parse_positive_count(document["byte_count"], f"{role} byte_count"),
        sha256=_require_sha256(document["sha256"], role),
    )


def _decode_document(payload: bytes) -> dict[str, object]:
    try:
        value = cast(
            object,
            json.loads(
                payload.decode("utf-8", errors="strict"),
                object_pairs_hook=_object_without_duplicates,
                parse_constant=_reject_nonfinite,
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise CanonicalReferenceError(
            "optimizer state artifact must be strict UTF-8 JSON"
        ) from error
    document = _closed(value, _FIELDS, "optimizer state artifact")
    if len(payload) > optimizer_state_descriptor_limit(document["optimizer_variant"]):
        raise CanonicalReferenceError(
            "expected_byte_count exceeds the selected descriptor metadata limit"
        )
    if _canonical_bytes(value) != payload:
        raise CanonicalReferenceError("optimizer state artifact must be canonical RFC 8785 JSON")
    return document


def decode_optimizer_state_artifact(
    payload: bytes, *, expected_byte_count: int, expected_sha256: str
) -> OptimizerStateArtifact:
    """Authenticate and strictly decode one current optimizer-state descriptor."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError("optimizer state artifact payload must be exact bytes")
    if (
        type(expected_byte_count) is not int
        or not 1 <= expected_byte_count <= MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT
    ):
        raise CanonicalReferenceError(
            "expected_byte_count must be within the authenticated descriptor metadata limit"
        )
    if len(payload) > MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT:
        raise CanonicalReferenceError("optimizer state artifact exceeds its fixed metadata limit")
    checked_sha256 = _require_sha256(expected_sha256, "expected optimizer state artifact")
    if len(payload) != expected_byte_count:
        raise CanonicalReferenceError("optimizer state artifact byte count mismatch")
    if not hmac.compare_digest(optimizer_state_artifact_sha256(payload), checked_sha256):
        raise CanonicalReferenceError("optimizer state artifact SHA-256 mismatch")
    if payload.startswith(b"\xef\xbb\xbf"):
        raise CanonicalReferenceError("optimizer state artifact must not have a UTF-8 BOM")
    document = _decode_document(payload)
    if document["contract_id"] != OPTIMIZER_STATE_CONTRACT_ID:
        raise CanonicalReferenceError("optimizer state contract_id is unsupported")
    artifact = OptimizerStateArtifact(
        configuration_sha256=_require_sha256(document["configuration_sha256"], "configuration"),
        optimizer_state_compatibility=optimizer_state_compatibility_from_document(
            document["optimizer_state_compatibility"]
        ),
        optimizer_state_compatibility_sha256=_require_sha256(
            document["optimizer_state_compatibility_sha256"],
            "optimizer_state_compatibility",
        ),
        optimizer_variant=cast(OptimizerVariant, document["optimizer_variant"]),
        parameter_generation_id=_require_sha256(
            document["parameter_generation_id"], "parameter_generation_id"
        ),
        state_tensorpack=_payload_from_document(document["state_tensorpack"], "state_tensorpack"),
        neuron_reset_generation_ledger=_payload_from_document(
            document["neuron_reset_generation_ledger"],
            "neuron_reset_generation_ledger",
        ),
    )
    if encode_optimizer_state_artifact(artifact) != payload:
        raise CanonicalReferenceError("optimizer state artifact disagrees with typed values")
    return artifact


__all__ = [
    "DESCRIPTOR_LIMIT_BY_VARIANT",
    "MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT",
    "MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT",
    "OPTIMIZER_STATE_CONTRACT_ID",
    "OptimizerStateArtifact",
    "PayloadIdentity",
    "decode_optimizer_state_artifact",
    "encode_optimizer_state_artifact",
    "optimizer_state_artifact_sha256",
    "payload_identity",
    "registered_descriptor_maximum",
]
