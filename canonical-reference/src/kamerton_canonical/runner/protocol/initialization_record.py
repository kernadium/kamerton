"""Exact ordinary non-golden initialization lineage representation."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Final, Literal, Never, cast, final

import rfc8785

from ...configuration import AuthenticatedInitializationInput, ConfigurationRecord, model_sha256
from ...configuration.consumed_versions import (
    VERSION_CATEGORIES,
    ConsumedVersions,
    consumed_versions_from_document,
    initialization_record_versions,
    snapshot_record_versions,
)
from ...configuration.errors import InitializationRecordError
from ...configuration.initialization_input import _revalidate_initialization_input
from ...configuration.json_fields import (
    CanonicalPayloadAuthSpec,
    authenticate_canonical_payload,
    reject_duplicate_json_keys,
)
from ...configuration.records import _revalidate_configuration_record
from ...errors import CanonicalReferenceError

INITIALIZATION_CONTRACT_ID: Final = "kamerton:initialization:1.0"
INITIALIZER_ALGORITHM_ID: Final = "h_fanin_d1_v1"
TENSORPACK_CONTRACT_ID: Final = "kamerton:tensorpack:1.0"
TENSORPACK_MEDIA_TYPE: Final = "application/vnd.kamerton.tensorpack.v1"

type InitializationContractIdentity = Literal["kamerton:initialization:1.0"]

_RECORD_FIELDS: Final = frozenset(
    {
        "contract_id",
        "initial_state_tensorpack_or_null",
        "initializer_algorithm_id",
        "model_sha256",
        "parameter_generation_id",
        "parameter_seed",
        "parameter_tensorpack",
        *VERSION_CATEGORIES,
    }
)
_REFERENCE_FIELDS: Final = frozenset(
    {"byte_count", "contract_id", "media_type", "name", "path", "sha256"}
)
_NAME: Final = re.compile(r"[a-z][a-z0-9_]*\Z", flags=re.ASCII)
_CONTRACT: Final = re.compile(
    r"kamerton:[a-z][a-z0-9_]*:(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\Z",
    flags=re.ASCII,
)
_MEDIA_TYPE: Final = re.compile(r"[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*\Z", flags=re.ASCII)
_SHA256: Final = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_SEED: Final = re.compile(r"0x[0-9a-f]{16}\Z", flags=re.ASCII)
_MAXIMUM_UNSIGNED_64: Final = 0xFFFF_FFFF_FFFF_FFFF
_MAXIMUM_UNSIGNED_64_DECIMAL_DIGITS: Final = 20


def _require_sha256(value: object, role: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise InitializationRecordError(f"{role} must be a lowercase SHA-256")
    return value


def _require_reference_path(value: object) -> str:
    if type(value) is not str or not value or "\0" in value:
        raise InitializationRecordError("artifact path must be a nonempty NUL-free string")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or str(path) != value
        or any(part in ("", ".", "..") for part in path.parts)
    ):
        raise InitializationRecordError(
            "artifact path must be canonical, relative, and traversal-free"
        )
    return value


def _require_byte_count(value: object) -> str:
    if (
        type(value) is not str
        or not value.isascii()
        or not value.isdecimal()
        or value.startswith("0")
        or len(value) > _MAXIMUM_UNSIGNED_64_DECIMAL_DIGITS
    ):
        raise InitializationRecordError(
            "artifact byte_count must be a positive canonical unsigned decimal"
        )
    if int(value) > _MAXIMUM_UNSIGNED_64:
        raise InitializationRecordError("artifact byte_count exceeds unsigned 64-bit range")
    return value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OrdinaryArtifactReference:
    """Carry exactly the six ordinary PROTOCOL-001 artifact-reference fields."""

    name: str
    contract_id: str
    media_type: str
    path: str
    byte_count: str
    sha256: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or _NAME.fullmatch(self.name) is None:
            raise InitializationRecordError("artifact name must be a registered role")
        if type(self.contract_id) is not str or _CONTRACT.fullmatch(self.contract_id) is None:
            raise InitializationRecordError("artifact contract_id is not registered")
        if type(self.media_type) is not str or _MEDIA_TYPE.fullmatch(self.media_type) is None:
            raise InitializationRecordError("artifact media_type is not canonical")
        _require_reference_path(self.path)
        _require_byte_count(self.byte_count)
        _require_sha256(self.sha256, "artifact sha256")


def _snapshot_reference(value: object, role: str) -> OrdinaryArtifactReference:
    if type(value) is not OrdinaryArtifactReference:
        raise InitializationRecordError(f"{role} must be an exact OrdinaryArtifactReference")
    try:
        return OrdinaryArtifactReference(
            name=value.name,
            contract_id=value.contract_id,
            media_type=value.media_type,
            path=value.path,
            byte_count=value.byte_count,
            sha256=value.sha256,
        )
    except AttributeError as error:
        raise InitializationRecordError(f"{role} has incomplete forged state") from error


def _require_tensorpack_reference(value: object, expected_name: str) -> OrdinaryArtifactReference:
    reference = _snapshot_reference(value, expected_name)
    if (
        reference.name != expected_name
        or reference.contract_id != TENSORPACK_CONTRACT_ID
        or reference.media_type != TENSORPACK_MEDIA_TYPE
    ):
        raise InitializationRecordError(
            f"{expected_name} must use its exact TensorPack artifact identity"
        )
    return reference


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class InitializationRecord:
    """Bind exact initialized parameter bytes to model, seed, PRNG, and optional state."""

    contract_id: InitializationContractIdentity
    model_sha256: str
    parameter_seed: str
    consumed_versions: ConsumedVersions
    initializer_algorithm_id: str
    parameter_tensorpack: OrdinaryArtifactReference
    parameter_generation_id: str
    initial_state_tensorpack_or_null: OrdinaryArtifactReference | None

    def __post_init__(self) -> None:
        if type(self.contract_id) is not str or self.contract_id != INITIALIZATION_CONTRACT_ID:
            raise InitializationRecordError("initialization contract_id is unsupported")
        _require_sha256(self.model_sha256, "model_sha256")
        if type(self.parameter_seed) is not str or _SEED.fullmatch(self.parameter_seed) is None:
            raise InitializationRecordError(
                "parameter_seed must be 0x plus 16 lowercase hexadecimal digits"
            )
        try:
            versions = snapshot_record_versions(
                self.consumed_versions, initialization_record_versions()
            )
        except CanonicalReferenceError as error:
            raise InitializationRecordError(str(error)) from error
        object.__setattr__(self, "consumed_versions", versions)
        if (
            type(self.initializer_algorithm_id) is not str
            or self.initializer_algorithm_id != INITIALIZER_ALGORITHM_ID
        ):
            raise InitializationRecordError("initializer_algorithm_id is unsupported")
        object.__setattr__(
            self,
            "parameter_tensorpack",
            _require_tensorpack_reference(self.parameter_tensorpack, "initial_parameters"),
        )
        _require_sha256(self.parameter_generation_id, "parameter_generation_id")
        state = self.initial_state_tensorpack_or_null
        if state is not None:
            state = _require_tensorpack_reference(state, "initial_optimizer_state_tensorpack")
        object.__setattr__(self, "initial_state_tensorpack_or_null", state)


def _snapshot_record(value: object) -> InitializationRecord:
    if type(value) is not InitializationRecord:
        raise InitializationRecordError("initialization record must use its exact type")
    try:
        return InitializationRecord(
            contract_id=value.contract_id,
            model_sha256=value.model_sha256,
            parameter_seed=value.parameter_seed,
            consumed_versions=value.consumed_versions,
            initializer_algorithm_id=value.initializer_algorithm_id,
            parameter_tensorpack=value.parameter_tensorpack,
            parameter_generation_id=value.parameter_generation_id,
            initial_state_tensorpack_or_null=value.initial_state_tensorpack_or_null,
        )
    except AttributeError as error:
        raise InitializationRecordError(
            "initialization record has incomplete forged state"
        ) from error


def initialization_record(
    *,
    configuration: ConfigurationRecord,
    initialization_input: AuthenticatedInitializationInput,
    parameter_tensorpack: OrdinaryArtifactReference,
    parameter_generation_id: str,
    initial_state_tensorpack_or_null: OrdinaryArtifactReference | None,
) -> InitializationRecord:
    """Build one ordinary lineage record from authenticated init inputs and output references."""

    checked_configuration = _revalidate_configuration_record(configuration)
    checked_input = _revalidate_initialization_input(initialization_input)
    if checked_configuration.workload_configuration is not None:
        raise InitializationRecordError("init requires null workload_configuration")
    if (checked_configuration.optimizer_configuration is None) is not (
        initial_state_tensorpack_or_null is None
    ):
        raise InitializationRecordError(
            "initial optimizer state presence must match optimizer_configuration"
        )
    return InitializationRecord(
        contract_id=INITIALIZATION_CONTRACT_ID,
        model_sha256=model_sha256(checked_configuration.model_configuration),
        parameter_seed=f"0x{checked_input.parameter_seed:016x}",
        consumed_versions=initialization_record_versions(),
        initializer_algorithm_id=INITIALIZER_ALGORITHM_ID,
        parameter_tensorpack=parameter_tensorpack,
        parameter_generation_id=parameter_generation_id,
        initial_state_tensorpack_or_null=initial_state_tensorpack_or_null,
    )


def _reference_document(value: OrdinaryArtifactReference) -> dict[str, object]:
    return {
        "name": value.name,
        "contract_id": value.contract_id,
        "media_type": value.media_type,
        "path": value.path,
        "byte_count": value.byte_count,
        "sha256": value.sha256,
    }


def _record_document(value: InitializationRecord) -> dict[str, object]:
    state = value.initial_state_tensorpack_or_null
    return {
        "contract_id": value.contract_id,
        "model_sha256": value.model_sha256,
        "parameter_seed": value.parameter_seed,
        **value.consumed_versions.document(),
        "initializer_algorithm_id": value.initializer_algorithm_id,
        "parameter_tensorpack": _reference_document(value.parameter_tensorpack),
        "parameter_generation_id": value.parameter_generation_id,
        "initial_state_tensorpack_or_null": (None if state is None else _reference_document(state)),
    }


def encode_initialization_record(value: InitializationRecord) -> bytes:
    """Encode one exact ordinary initialization record as canonical RFC 8785 bytes."""

    try:
        record = _snapshot_record(value)
        return rfc8785.dumps(cast(Any, _record_document(record)))
    except rfc8785.CanonicalizationError as error:
        raise InitializationRecordError(
            "initialization record cannot be represented as RFC 8785 JSON"
        ) from error


def initialization_record_sha256(payload: bytes) -> str:
    """Return the exact byte identity of one initialization record."""

    if type(payload) is not bytes:
        raise InitializationRecordError("initialization record payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


_INITIALIZATION_RECORD_AUTH_SPEC: Final = CanonicalPayloadAuthSpec(
    role="initialization record",
    error_type=InitializationRecordError,
    reject_bom=False,
)


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    return reject_duplicate_json_keys(
        pairs,
        message_prefix="duplicate initialization record field",
        error_factory=InitializationRecordError,
    )


def _reject_number(value: str) -> Never:
    raise InitializationRecordError(f"unsupported initialization record number: {value}")


def _closed(value: object, fields: frozenset[str], role: str) -> dict[str, object]:
    if type(value) is not dict:
        raise InitializationRecordError(f"{role} must be one JSON object")
    document = cast(dict[str, object], value)
    if frozenset(document) != fields:
        raise InitializationRecordError(f"{role} fields are incomplete or unknown")
    return document


def _reference_from_document(value: object) -> OrdinaryArtifactReference:
    document = _closed(value, _REFERENCE_FIELDS, "artifact reference")
    return OrdinaryArtifactReference(
        name=cast(str, document["name"]),
        contract_id=cast(str, document["contract_id"]),
        media_type=cast(str, document["media_type"]),
        path=cast(str, document["path"]),
        byte_count=cast(str, document["byte_count"]),
        sha256=cast(str, document["sha256"]),
    )


def _authenticate(payload: bytes, expected_byte_count: int, expected_sha256: str) -> None:
    authenticate_canonical_payload(
        payload,
        expected_byte_count,
        expected_sha256,
        _INITIALIZATION_RECORD_AUTH_SPEC,
    )


def _versions_from_document(document: dict[str, object]) -> ConsumedVersions:
    try:
        return consumed_versions_from_document(
            {category: document[category] for category in VERSION_CATEGORIES}
        )
    except CanonicalReferenceError as error:
        raise InitializationRecordError(str(error)) from error


def decode_initialization_record(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> InitializationRecord:
    """Authenticate and decode only the exact current initialization record."""

    _authenticate(payload, expected_byte_count, expected_sha256)
    if payload.startswith(b"\xef\xbb\xbf"):
        raise InitializationRecordError("initialization record must not have a UTF-8 BOM")
    try:
        decoded = cast(
            object,
            json.loads(
                payload.decode("utf-8", errors="strict"),
                object_pairs_hook=_object_without_duplicates,
                parse_constant=_reject_number,
                parse_float=_reject_number,
            ),
        )
    except InitializationRecordError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as error:
        raise InitializationRecordError(
            "initialization record must be strict UTF-8 JSON"
        ) from error
    document = _closed(decoded, _RECORD_FIELDS, "initialization record")
    state_document = document["initial_state_tensorpack_or_null"]
    record = InitializationRecord(
        contract_id=cast(InitializationContractIdentity, document["contract_id"]),
        model_sha256=cast(str, document["model_sha256"]),
        parameter_seed=cast(str, document["parameter_seed"]),
        consumed_versions=_versions_from_document(document),
        initializer_algorithm_id=cast(str, document["initializer_algorithm_id"]),
        parameter_tensorpack=_reference_from_document(document["parameter_tensorpack"]),
        parameter_generation_id=cast(str, document["parameter_generation_id"]),
        initial_state_tensorpack_or_null=(
            None if state_document is None else _reference_from_document(state_document)
        ),
    )
    if encode_initialization_record(record) != payload:
        raise InitializationRecordError("initialization record bytes disagree with typed values")
    return record


__all__ = [
    "INITIALIZATION_CONTRACT_ID",
    "INITIALIZER_ALGORITHM_ID",
    "TENSORPACK_CONTRACT_ID",
    "TENSORPACK_MEDIA_TYPE",
    "InitializationRecord",
    "OrdinaryArtifactReference",
    "decode_initialization_record",
    "encode_initialization_record",
    "initialization_record",
    "initialization_record_sha256",
]
