"""Engine-owned capability identities and pre-publication evidence bindings."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Final, Never, cast

import rfc8785
from kamerton_python_shared.configuration.identity_metadata import require_lower_sha256

# Registered by the stamped Python package layout (spec/python-package-layout.json, python_triton).
CAPABILITY_ENGINE_ID: Final = "python_triton"
CAPABILITY_BACKEND_ID: Final = "gpu_triton"
CAPABILITY_PROVIDER_ID: Final = "project_owned_triton"
CAPABILITY_TARGET_ID: Final = "gpu"
CAPABILITY_DEVICE_ID: Final = "hip_gpu0"
CAPABILITY_VECTOR_INSTRUCTION_MECHANISM: Final = "vector_alu"
PYTHON_TARGET_IDENTITY_SCHEME: Final = "torch_gcn_arch_name"


class CapabilitySnapshotError(ValueError):
    """A capability observation cannot form one authenticated engine snapshot."""


def _reject_nonfinite(value: str) -> Never:
    raise CapabilitySnapshotError(f"capability evidence contains non-finite JSON: {value}")


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    document: dict[str, object] = {}
    for name, value in pairs:
        if name in document:
            raise CapabilitySnapshotError(f"duplicate capability evidence field: {name}")
        document[name] = value
    return document


def require_identity(value: object, role: str) -> str:
    """Admit one nonempty, whitespace-free identity token."""

    if type(value) is not str or not value or any(character.isspace() for character in value):
        raise CapabilitySnapshotError(f"{role} must be a nonempty identity token")
    return value


def require_sha256(value: object, role: str) -> str:
    """Admit one lowercase SHA-256 identity."""

    return require_lower_sha256(value, CapabilitySnapshotError, f"{role} must be lowercase SHA-256")


def require_json_pointer(value: object) -> str:
    """Admit one RFC 6901 pointer without interpreting its target."""

    if type(value) is not str or (value and not value.startswith("/")):
        raise CapabilitySnapshotError("evidence JSON pointer must be RFC 6901 syntax")
    for index, character in enumerate(value):
        if character == "~" and (index + 1 == len(value) or value[index + 1] not in ("0", "1")):
            raise CapabilitySnapshotError("evidence JSON pointer has an invalid escape")
    return value


@dataclass(frozen=True, slots=True)
class TargetIdentity:
    """One projection-native target identity observed from the executed runtime."""

    scheme: str
    value: str

    def __post_init__(self) -> None:
        require_identity(self.scheme, "target identity scheme")
        require_identity(self.value, "target identity value")


@dataclass(frozen=True, slots=True)
class CapabilityDeviceIdentity:
    """The exact device route bound into every runtime-query observation."""

    engine_id: str
    backend_id: str
    provider_id: str
    device_id: str
    target_identity: TargetIdentity

    def __post_init__(self) -> None:
        require_identity(self.engine_id, "engine_id")
        require_identity(self.backend_id, "backend_id")
        require_identity(self.provider_id, "provider_id")
        require_identity(self.device_id, "device_id")
        if type(self.target_identity) is not TargetIdentity:
            raise CapabilitySnapshotError("target_identity must be an exact TargetIdentity")


@dataclass(frozen=True, slots=True)
class CapabilityEvidenceArtifact:
    """Canonical probe bytes awaiting runner-owned retention and publication."""

    canonical_bytes: bytes
    assessment_identity: str
    producer_identity_sha256: str

    def __post_init__(self) -> None:
        if type(self.canonical_bytes) is not bytes or not self.canonical_bytes:
            raise CapabilitySnapshotError("capability evidence must be nonempty exact bytes")
        require_sha256(self.assessment_identity, "assessment identity")
        require_sha256(self.producer_identity_sha256, "producer identity")
        document = self._document()
        if document.get("assessment_identity") != self.assessment_identity:
            raise CapabilitySnapshotError("artifact assessment identity field mismatched")
        if document.get("producer_identity_sha256") != self.producer_identity_sha256:
            raise CapabilitySnapshotError("artifact producer identity field mismatched")
        assessment_material = dict(document)
        assessment_material.pop("assessment_identity")
        observed_assessment_identity = hashlib.sha256(
            rfc8785.dumps(cast(Any, assessment_material))
        ).hexdigest()
        if observed_assessment_identity != self.assessment_identity:
            raise CapabilitySnapshotError("artifact assessment material identity mismatched")

    @property
    def byte_count(self) -> int:
        """Return the exact canonical artifact extent."""

        return len(self.canonical_bytes)

    @property
    def sha256(self) -> str:
        """Return the retained-byte identity a future runner must publish."""

        return hashlib.sha256(self.canonical_bytes).hexdigest()

    def resolve_json_pointer(self, pointer: str) -> object:
        """Resolve one exact RFC 6901 pointer inside the authenticated canonical artifact."""

        path = require_json_pointer(pointer)
        value: object = self._document()
        if not path:
            return value
        for encoded_token in path[1:].split("/"):
            token = encoded_token.replace("~1", "/").replace("~0", "~")
            if type(value) is dict:
                document = cast(dict[str, object], value)
                if token not in document:
                    raise CapabilitySnapshotError("evidence JSON pointer does not resolve")
                value = document[token]
            elif type(value) is list:
                items = cast(list[object], value)
                if (
                    not token.isascii()
                    or not token.isdecimal()
                    or (len(token) > 1 and token.startswith("0"))
                ):
                    raise CapabilitySnapshotError("evidence JSON pointer array index is invalid")
                try:
                    index = int(token)
                except ValueError as error:
                    raise CapabilitySnapshotError(
                        "evidence JSON pointer does not resolve"
                    ) from error
                if index >= len(items):
                    raise CapabilitySnapshotError("evidence JSON pointer does not resolve")
                value = items[index]
            else:
                raise CapabilitySnapshotError("evidence JSON pointer traverses a scalar")
        return value

    def _document(self) -> dict[str, object]:
        try:
            decoded = cast(
                object,
                json.loads(
                    self.canonical_bytes.decode("utf-8", errors="strict"),
                    object_pairs_hook=_object_without_duplicates,
                    parse_constant=_reject_nonfinite,
                ),
            )
            if rfc8785.dumps(cast(Any, decoded)) != self.canonical_bytes:
                raise CapabilitySnapshotError("capability evidence is not RFC 8785 canonical")
        except CapabilitySnapshotError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, rfc8785.CanonicalizationError) as error:
            raise CapabilitySnapshotError("capability evidence is not canonical JSON") from error
        if type(decoded) is not dict:
            raise CapabilitySnapshotError("capability evidence must be one JSON object")
        return cast(dict[str, object], decoded)


@dataclass(frozen=True, slots=True)
class RuntimeQueryBinding:
    """Engine portion of a future protocol runtime_query evidence reference."""

    assessment_identity: str
    evidence_byte_count: int
    evidence_sha256: str
    evidence_json_pointer: str
    executed_device_identity: CapabilityDeviceIdentity

    def __post_init__(self) -> None:
        require_sha256(self.assessment_identity, "assessment identity")
        if type(self.evidence_byte_count) is not int or self.evidence_byte_count <= 0:
            raise CapabilitySnapshotError("evidence byte count must be positive")
        require_sha256(self.evidence_sha256, "evidence identity")
        require_json_pointer(self.evidence_json_pointer)
        if type(self.executed_device_identity) is not CapabilityDeviceIdentity:
            raise CapabilitySnapshotError(
                "runtime query must bind an exact executed device identity"
            )

    def authenticate_artifact(self, artifact: CapabilityEvidenceArtifact) -> None:
        """Recheck the common identity before a runner adds path and argv fields."""

        if type(artifact) is not CapabilityEvidenceArtifact:
            raise CapabilitySnapshotError("runtime query requires exact capability evidence")
        if (
            self.assessment_identity != artifact.assessment_identity
            or self.evidence_byte_count != artifact.byte_count
            or self.evidence_sha256 != artifact.sha256
        ):
            raise CapabilitySnapshotError("runtime query evidence identity mismatched")

    def authenticate_value(
        self,
        artifact: CapabilityEvidenceArtifact,
        expected_value: object,
    ) -> None:
        """Authenticate the artifact and the exact JSON value selected by this binding."""

        self.authenticate_artifact(artifact)
        observed = artifact.resolve_json_pointer(self.evidence_json_pointer)
        if type(observed) is not type(expected_value) or observed != expected_value:
            raise CapabilitySnapshotError("runtime query evidence value mismatched")


def bind_runtime_query(
    artifact: CapabilityEvidenceArtifact,
    pointer: str,
    device_identity: CapabilityDeviceIdentity,
) -> RuntimeQueryBinding:
    """Bind one artifact location to the exact executed device identity."""

    if type(artifact) is not CapabilityEvidenceArtifact:
        raise CapabilitySnapshotError("runtime query requires exact capability evidence")
    if type(device_identity) is not CapabilityDeviceIdentity:
        raise CapabilitySnapshotError("runtime query requires exact device identity")
    return RuntimeQueryBinding(
        artifact.assessment_identity,
        artifact.byte_count,
        artifact.sha256,
        pointer,
        device_identity,
    )


@dataclass(frozen=True, slots=True)
class CapabilityPredicateReference:
    """One exact evaluated predicate used by a not-applicable fact slot."""

    predicate_id: str
    predicate_value: bool

    def __post_init__(self) -> None:
        require_identity(self.predicate_id, "predicate_id")
        if type(self.predicate_value) is not bool:
            raise CapabilitySnapshotError("predicate_value must be boolean")


__all__ = [
    "CAPABILITY_BACKEND_ID",
    "CAPABILITY_DEVICE_ID",
    "CAPABILITY_ENGINE_ID",
    "CAPABILITY_PROVIDER_ID",
    "CAPABILITY_TARGET_ID",
    "CAPABILITY_VECTOR_INSTRUCTION_MECHANISM",
    "PYTHON_TARGET_IDENTITY_SCHEME",
    "CapabilityDeviceIdentity",
    "CapabilityEvidenceArtifact",
    "CapabilityPredicateReference",
    "CapabilitySnapshotError",
    "RuntimeQueryBinding",
    "TargetIdentity",
    "bind_runtime_query",
]
