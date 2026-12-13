"""Five-field protocol content projection; callers authenticate source bytes first."""

import hashlib
import re
from typing import Any, TypeGuard

from .artifact_identity import ArtifactReference
from .initialization_record import OrdinaryArtifactReference
from .request_records import ParsedRequest, RequestArtifactReference

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def is_lower_sha256(value: object) -> TypeGuard[str]:
    """Require the exact retained lowercase SHA-256 representation."""

    return type(value) is str and _LOWER_SHA256.fullmatch(value) is not None


def payload_digest_matches(payload: object, expected_sha256: object) -> bool:
    """Authenticate immutable bytes without selecting a consumer refusal or verdict."""

    return (
        type(payload) is bytes
        and is_lower_sha256(expected_sha256)
        and hashlib.sha256(payload).hexdigest() == expected_sha256
    )


def byte_payload_matches(
    payload: object, expected_byte_count: int, expected_sha256: object
) -> bool:
    """Preserve the existing byte-type, count, and digest admission order."""

    return (
        type(payload) is bytes
        and len(payload) == expected_byte_count
        and payload_digest_matches(payload, expected_sha256)
    )


def payload_sha256(payload: bytes) -> str:
    """Hash the original bytes without normalization."""

    return hashlib.sha256(payload).hexdigest()


def content_identity(reference: RequestArtifactReference) -> dict[str, str]:
    """Remove only the relocatable path from an already authenticated artifact reference."""

    return {
        "name": reference.name,
        "contract_id": reference.contract_id,
        "media_type": reference.media_type,
        "byte_count": reference.byte_count,
        "sha256": reference.sha256,
    }


def payload_identity(name: str, contract: str, media: str, payload: bytes) -> dict[str, Any]:
    """Project actual immutable bytes without selecting or evaluating an engine route."""

    if type(payload) is not bytes or not payload:
        raise ValueError("selftest identities require actual nonempty immutable payloads")
    return {
        "name": name,
        "contract_id": contract,
        "media_type": media,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def pack_identity(
    reference: ArtifactReference, payload: bytes, *, expected: bool
) -> dict[str, Any]:
    """Bind a retained answer's byte identity; numerical verdicts remain consumer-owned."""

    identity = payload_identity(
        reference.role, reference.contract_id, reference.media_type, payload
    )
    if expected and (identity["byte_count"], identity["sha256"]) != (
        reference.byte_count,
        reference.sha256,
    ):
        raise ValueError("selftest expected pack differs from retained answer identity")
    return identity


def output_reference(request: ParsedRequest, name: str, payload: bytes) -> RequestArtifactReference:
    """Bind an already declared output to exact bytes supplied by its engine."""

    declaration = next(item for item in request.expected_outputs if item.name == name)
    return RequestArtifactReference(
        name=name,
        contract_id=declaration.contract_id,
        media_type=declaration.media_type,
        path=declaration.path,
        byte_count=str(len(payload)),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def same_initial_payload(
    current: RequestArtifactReference, initial: OrdinaryArtifactReference | None
) -> bool:
    """Compare the exact four retained content fields, excluding path and role aliases."""

    return initial is not None and (
        current.contract_id,
        current.media_type,
        current.byte_count,
        current.sha256,
    ) == (initial.contract_id, initial.media_type, initial.byte_count, initial.sha256)


__all__ = [
    "byte_payload_matches",
    "content_identity",
    "is_lower_sha256",
    "output_reference",
    "pack_identity",
    "payload_digest_matches",
    "payload_identity",
    "payload_sha256",
    "same_initial_payload",
]
