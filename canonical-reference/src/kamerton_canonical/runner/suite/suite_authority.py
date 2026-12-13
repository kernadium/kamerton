"""Derive the complete suite generation identity from exact authority and source bytes."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Never, cast, final

import rfc8785

import witnesses.numerics_study.numerics_configuration_study as study
import witnesses.numerics_study.numerics_runtime_attestation as runtime

from ...errors import CanonicalReferenceError
from ..protocol.artifact_identity import (
    PRE_GOLDEN_DECISION_IDS,
    GenerationIdentity,
    require_input_files,
)
from ..protocol.consumed_versions import SOURCE_VERSION_PATH, consumed_versions_from_document
from .generation_source import (
    GenerationSourceError,
    committed_generation_source,
    require_public_generation_source,
)
from .numerics_profile_admission import require_pinned_cpython
from .suite_records import generation_identity_document

GENERATOR_ID: Final = "canonical_golden_generator_v1"
CANONICAL_NUMERICS_ID: Final = "canonical_r32_pinned_numpy_2_5_5_v1"
RUNTIME_ATTESTATION_CONTRACT: Final = "kamerton:runtime_attestation:1.0"
RUNTIME_ATTESTATION_MEDIA_TYPE: Final = "application/json"
_SHA256_LENGTH: Final = 64
_RUNTIME_FIELDS: Final = frozenset(
    {
        "canonical_numerics_id",
        "contract_id",
        "requested_environment",
        "requested_openblas",
        "resolved_attestation",
    }
)
_PINNED_PROVIDER: Final = "scipy-openblas"
_PINNED_VERSION: Final = "0.3.34.237.2"
_PINNED_CORE: Final = "Haswell"
_PINNED_DISABLED_FEATURES: Final = "X86_V4"
# Contract: NUMERICS-001 fixes the L2 cache size OpenBLAS assumes, in KB, so blocking cannot vary.
_PINNED_L2_SIZE: Final = "2048"
_NUMERICS_DECISION_PATH: Final = "spec/decisions/NUMERICS-001.json"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationProducer:
    """Name the executing generator and any additional semantic data inputs."""

    generator_id: str
    executing_source_root: Path
    input_files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.input_files) is not tuple:
            raise CanonicalReferenceError("generator data inputs must be a tuple")
        if self.input_files:
            require_input_files(self.input_files)


def _duplicate_free_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise CanonicalReferenceError(f"protected decision contains duplicate field: {name}")
        result[name] = value
    return result


def _reject_nonfinite(value: str) -> Never:
    raise CanonicalReferenceError(f"protected decision contains non-finite number: {value}")


def _strict_json_object(payload: bytes, role: str) -> dict[str, object]:
    if type(payload) is not bytes:
        raise CanonicalReferenceError(f"{role} payload must be exact bytes")
    try:
        document = cast(
            object,
            json.loads(
                payload.decode("utf-8", errors="strict"),
                object_pairs_hook=_duplicate_free_object,
                parse_constant=_reject_nonfinite,
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise CanonicalReferenceError(f"{role} must be strict JSON") from error
    if type(document) is not dict:
        raise CanonicalReferenceError(f"{role} must contain one JSON object")
    result = cast(dict[str, object], document)
    if rfc8785.dumps(cast(Any, result)) != payload:
        raise CanonicalReferenceError(f"{role} bytes must be canonical RFC 8785 JSON")
    return result


def _validate_decision_payload(payload: bytes, decision_id: str) -> None:
    decision = _strict_json_object(payload, decision_id)
    if decision.get("decision_id") != decision_id:
        raise CanonicalReferenceError(f"{decision_id} file carries another decision identity")


def _decision_payloads(payloads: Mapping[str, bytes]) -> tuple[tuple[str, bytes], ...]:
    values: list[tuple[str, bytes]] = []
    for decision_id in PRE_GOLDEN_DECISION_IDS:
        relative_path = f"spec/decisions/{decision_id}.json"
        payload = payloads[relative_path]
        if not payload:
            raise CanonicalReferenceError(f"protected decision {decision_id} is empty")
        _validate_decision_payload(payload, decision_id)
        values.append((decision_id, payload))
    return tuple(values)


def _generation_input_paths(generator_input_files: tuple[str, ...]) -> tuple[str, ...]:
    decision_paths = tuple(
        f"spec/decisions/{decision_id}.json" for decision_id in PRE_GOLDEN_DECISION_IDS
    )
    return tuple(
        sorted(
            {*generator_input_files, *decision_paths, SOURCE_VERSION_PATH},
            key=lambda value: value.encode("utf-8"),
        )
    )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeAttestationArtifact:
    """Carry validated helper output as immutable canonical subdocuments."""

    requested_environment_payload: bytes
    requested_openblas_payload: bytes
    resolved_attestation_payload: bytes

    def __post_init__(self) -> None:
        try:
            request = runtime.request_from_record(
                _strict_json_object(self.requested_openblas_payload, "requested OpenBLAS"),
                _strict_json_object(self.requested_environment_payload, "requested environment"),
            )
            if request != _runtime_request():
                raise CanonicalReferenceError(
                    "runtime attestation request differs from the pinned generation request"
                )
            resolved = _strict_json_object(
                self.resolved_attestation_payload, "resolved runtime attestation"
            )
            runtime.validate_attestation(resolved, request)
        except runtime.NumericsRuntimeError as error:
            raise CanonicalReferenceError("runtime attestation helper validation failed") from error


def _canonical_object_payload(value: object, role: str) -> bytes:
    if type(value) is not dict:
        raise CanonicalReferenceError(f"{role} helper output must be one exact object")
    return rfc8785.dumps(cast(Any, value))


def _runtime_request() -> runtime.RuntimeRequest:
    return runtime.RuntimeRequest(
        _PINNED_PROVIDER,
        _PINNED_VERSION,
        runtime.PINNED_OPENBLAS_CONFIGURATION,
        1,  # Contract: NUMERICS-001 pins one OpenBLAS thread for generation.
        _PINNED_CORE,
        _PINNED_DISABLED_FEATURES,
        openblas_l2_size=_PINNED_L2_SIZE,
    )


def capture_runtime_attestation() -> RuntimeAttestationArtifact:
    """Run and revalidate the existing fresh-process helper before wrapping its bytes."""

    request = _runtime_request()
    try:
        producing_process = runtime.attest_runtime(request)
        runtime.validate_attestation(producing_process, request)
        record = study.run_study(request)
    except (runtime.NumericsRuntimeError, study.NumericsStudyError) as error:
        raise CanonicalReferenceError("pinned runtime attestation capture failed") from error
    requested_environment = record.get("requested_environment")
    requested_openblas = record.get("requested_openblas")
    resolved = record.get("runtime_attestation")
    try:
        validated_resolved = runtime.validate_attestation(resolved, request)
    except runtime.NumericsRuntimeError as error:
        raise CanonicalReferenceError("pinned runtime attestation revalidation failed") from error
    if producing_process != validated_resolved:
        raise CanonicalReferenceError(
            "runtime helper result differs from the byte-producing process attestation"
        )
    return RuntimeAttestationArtifact(
        requested_environment_payload=_canonical_object_payload(
            requested_environment, "requested environment"
        ),
        requested_openblas_payload=_canonical_object_payload(
            requested_openblas, "requested OpenBLAS"
        ),
        resolved_attestation_payload=_canonical_object_payload(
            resolved, "resolved runtime attestation"
        ),
    )


def encode_runtime_attestation(value: RuntimeAttestationArtifact) -> bytes:
    """Encode the approved runtime-attestation wrapper after typed validation."""

    if type(value) is not RuntimeAttestationArtifact:
        raise CanonicalReferenceError("runtime attestation must use its exact artifact type")
    document = {
        "canonical_numerics_id": CANONICAL_NUMERICS_ID,
        "contract_id": RUNTIME_ATTESTATION_CONTRACT,
        "requested_environment": _strict_json_object(
            value.requested_environment_payload, "requested environment"
        ),
        "requested_openblas": _strict_json_object(
            value.requested_openblas_payload, "requested OpenBLAS"
        ),
        "resolved_attestation": _strict_json_object(
            value.resolved_attestation_payload, "resolved runtime attestation"
        ),
    }
    return rfc8785.dumps(cast(Any, document))


def decode_runtime_attestation(
    payload: bytes, *, expected_byte_count: int, expected_sha256: str
) -> RuntimeAttestationArtifact:
    """Authenticate and strictly round-trip the sole approved wrapper version."""

    valid_external = (
        type(payload) is bytes
        and type(expected_byte_count) is int
        and expected_byte_count >= 0
        and type(expected_sha256) is str
        and len(expected_sha256) == _SHA256_LENGTH
        and all(character in "0123456789abcdef" for character in expected_sha256)
    )
    if not valid_external:
        raise CanonicalReferenceError("runtime attestation external identity is invalid")
    if len(payload) != expected_byte_count or not hmac.compare_digest(
        hashlib.sha256(payload).hexdigest(), expected_sha256
    ):
        raise CanonicalReferenceError("runtime attestation external identity mismatched")
    document = _strict_json_object(payload, "runtime attestation wrapper")
    if frozenset(document) != _RUNTIME_FIELDS:
        raise CanonicalReferenceError(
            "runtime attestation wrapper fields are incomplete or unknown"
        )
    if document["contract_id"] != RUNTIME_ATTESTATION_CONTRACT:
        raise CanonicalReferenceError("runtime attestation contract identity is unsupported")
    if document["canonical_numerics_id"] != CANONICAL_NUMERICS_ID:
        raise CanonicalReferenceError("runtime attestation canonical numerics identity mismatched")
    artifact = RuntimeAttestationArtifact(
        requested_environment_payload=_canonical_object_payload(
            document["requested_environment"], "requested environment"
        ),
        requested_openblas_payload=_canonical_object_payload(
            document["requested_openblas"], "requested OpenBLAS"
        ),
        resolved_attestation_payload=_canonical_object_payload(
            document["resolved_attestation"], "resolved runtime attestation"
        ),
    )
    if encode_runtime_attestation(artifact) != payload:
        raise CanonicalReferenceError("runtime attestation bytes disagree with typed values")
    return artifact


def build_generation_identity(
    *,
    source_root: Path,
    reference_revision: str | None,
    runtime_attestation_payload: bytes,
    producer: GenerationProducer,
    reference_public_commit: str | None = None,
) -> GenerationIdentity:
    """Validate semantic inputs/runtime and return reproducible, fingerprint-free metadata."""

    try:
        if source_root.resolve() != producer.executing_source_root.resolve():
            raise CanonicalReferenceError(
                "generation source root differs from the executing generator checkout"
            )
    except OSError as error:
        raise CanonicalReferenceError("cannot resolve the executing generator checkout") from error
    if type(runtime_attestation_payload) is not bytes or not runtime_attestation_payload:
        raise CanonicalReferenceError("runtime attestation must be nonempty exact bytes")
    runtime_sha256 = hashlib.sha256(runtime_attestation_payload).hexdigest()
    decode_runtime_attestation(
        runtime_attestation_payload,
        expected_byte_count=len(runtime_attestation_payload),
        expected_sha256=runtime_sha256,
    )
    try:
        committed = committed_generation_source(
            source_root=source_root,
            supplied_revision=reference_revision,
            source_paths=_generation_input_paths(producer.input_files),
        )
        require_public_generation_source(
            source_root,
            reference_public_commit,
            committed.source_tree,
            _generation_input_paths(producer.input_files),
        )
    except GenerationSourceError as error:
        raise CanonicalReferenceError(str(error)) from error
    committed_payloads = dict(committed.payloads)
    _decision_payloads(committed_payloads)
    require_pinned_cpython(
        _strict_json_object(committed_payloads[_NUMERICS_DECISION_PATH], "NUMERICS-001")
    )
    versions = consumed_versions_from_document(
        _strict_json_object(committed_payloads[SOURCE_VERSION_PATH], "consumed versions")
    )
    return GenerationIdentity(
        consumed_versions=versions,
        generator_id=producer.generator_id,
        canonical_numerics_id=CANONICAL_NUMERICS_ID,
        input_files=_generation_input_paths(producer.input_files),
    )


def generation_identity_payload(identity: GenerationIdentity) -> bytes:
    """Encode the existing manifest generation subrecord for lineage hashing."""

    if type(identity) is not GenerationIdentity:
        raise CanonicalReferenceError("generation identity must use its exact type")
    document = generation_identity_document(identity)
    return rfc8785.dumps(cast(Any, document))


__all__ = [
    "CANONICAL_NUMERICS_ID",
    "GENERATOR_ID",
    "RUNTIME_ATTESTATION_CONTRACT",
    "RUNTIME_ATTESTATION_MEDIA_TYPE",
    "GenerationProducer",
    "RuntimeAttestationArtifact",
    "build_generation_identity",
    "capture_runtime_attestation",
    "decode_runtime_attestation",
    "encode_runtime_attestation",
    "generation_identity_payload",
]
