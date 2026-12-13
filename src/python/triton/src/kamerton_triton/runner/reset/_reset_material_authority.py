"""Authority snapshot and initialization-lineage authentication for python_triton reset material.

A reset-material provider is built from six byte authorities: the target training
configuration and the ordinary initialization record of the current parameter lineage. They
are snapshotted once and authenticated here before any request can be served; the result
binds python_triton's own model configuration to the exact seed that PRNG-001 explicit_neuron_reset
reuses as its Philox key.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Never, Protocol, final

from kamerton_canonical.configuration import model_sha256
from kamerton_canonical.configuration import (
    parse_configuration as parse_canonical_configuration,
)
from kamerton_canonical.configuration import (
    validate_configuration as validate_canonical_configuration,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    decode_initialization_record,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    ModelConfiguration,
    parse_configuration,
)

# contract: NAMESPACE-001 parameter_seed wire form is "0x" plus 16 lowercase hexadecimal digits.
_SEED_PREFIX_LENGTH: Final = 2
_HEXADECIMAL_RADIX: Final = 16


class ResetMaterialErrorCode(StrEnum):
    """Stable reasons why no complete python_triton reset-material result was published."""

    INVALID_AUTHORITY = "invalid_authority"
    CONFIGURATION_AUTHENTICATION_FAILED = "configuration_authentication_failed"
    OPTIMIZER_NOT_CONFIGURED = "optimizer_not_configured"
    INITIALIZATION_RECORD_AUTHENTICATION_FAILED = "initialization_record_authentication_failed"
    INITIALIZATION_LINEAGE_MISMATCH = "initialization_lineage_mismatch"
    INVALID_REQUEST = "invalid_request"
    REQUEST_CONFIGURATION_MISMATCH = "request_configuration_mismatch"
    REQUEST_LINEAGE_MISMATCH = "request_lineage_mismatch"
    REQUEST_SEED_MISMATCH = "request_seed_mismatch"
    REQUEST_PRNG_MISMATCH = "request_prng_mismatch"
    INVALID_SELECTION = "invalid_selection"
    SELECTION_OUTSIDE_PLAN = "selection_outside_plan"
    SELECTION_COHORT_MISMATCH = "selection_cohort_mismatch"
    GENERATION_OUTSIDE_DOMAIN = "generation_outside_domain"
    MATERIALIZATION_FAILED = "materialization_failed"
    ALLOCATION_FAILED = "allocation_failed"
    SOURCE_CLOSED = "source_closed"


class ResetMaterialError(RuntimeError):
    """Refuse reset material before any partial result or byte source is published."""

    def __init__(self, code: ResetMaterialErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


def _refuse(code: ResetMaterialErrorCode, message: str) -> Never:
    raise ResetMaterialError(code, message)


class ResetAuthorityFields(Protocol):
    """Name the six byte authorities a reset authority record exposes for one snapshot."""

    @property
    def configuration_payload(self) -> bytes: ...
    @property
    def configuration_byte_count(self) -> int: ...
    @property
    def configuration_digest(self) -> str: ...
    @property
    def initialization_record_payload(self) -> bytes: ...
    @property
    def initialization_record_byte_count(self) -> int: ...
    @property
    def initialization_record_digest(self) -> str: ...


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetAuthority:
    """Carry the exact configuration and initialization-record byte authorities."""

    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    initialization_record_payload: bytes
    initialization_record_byte_count: int
    initialization_record_digest: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AuthenticatedResetLineage:
    """Bind one authenticated authority snapshot to its model and its PRNG-001 key."""

    authority: OptimizerResetAuthority
    model_configuration: ModelConfiguration
    initialization_record: InitializationRecord
    parameter_seed: int


def _snapshot_authority(authority: ResetAuthorityFields) -> OptimizerResetAuthority:
    try:
        snapshot = OptimizerResetAuthority(
            configuration_payload=authority.configuration_payload,
            configuration_byte_count=authority.configuration_byte_count,
            configuration_digest=authority.configuration_digest,
            initialization_record_payload=authority.initialization_record_payload,
            initialization_record_byte_count=authority.initialization_record_byte_count,
            initialization_record_digest=authority.initialization_record_digest,
        )
    except AttributeError as error:
        raise ResetMaterialError(
            ResetMaterialErrorCode.INVALID_AUTHORITY,
            "reset authority lacks one of its six byte authorities",
        ) from error
    exact_types = (
        (snapshot.configuration_payload, bytes),
        (snapshot.configuration_byte_count, int),
        (snapshot.configuration_digest, str),
        (snapshot.initialization_record_payload, bytes),
        (snapshot.initialization_record_byte_count, int),
        (snapshot.initialization_record_digest, str),
    )
    if any(type(value) is not expected for value, expected in exact_types):
        _refuse(
            ResetMaterialErrorCode.INVALID_AUTHORITY,
            "reset authority values must be exact bytes, int and str",
        )
    return snapshot


def _training_configuration(authority: OptimizerResetAuthority) -> AdmittedConfiguration:
    try:
        configuration = parse_configuration(
            authority.configuration_payload,
            expected_byte_count=authority.configuration_byte_count,
            expected_sha256=authority.configuration_digest,
        )
    except ConfigurationError as error:
        raise ResetMaterialError(
            ResetMaterialErrorCode.CONFIGURATION_AUTHENTICATION_FAILED,
            "reset configuration bytes do not match their authenticated count and digest",
        ) from error
    if configuration.optimizer_configuration is None:
        _refuse(
            ResetMaterialErrorCode.OPTIMIZER_NOT_CONFIGURED,
            "optimizer reset requires a training configuration",
        )
    return configuration


def _model_identity(authority: OptimizerResetAuthority) -> str:
    try:
        parsed = parse_canonical_configuration(
            authority.configuration_payload,
            expected_byte_count=authority.configuration_byte_count,
            expected_sha256=authority.configuration_digest,
        )
        return model_sha256(validate_canonical_configuration(parsed).model_configuration)
    except CanonicalReferenceError as error:
        raise ResetMaterialError(
            ResetMaterialErrorCode.CONFIGURATION_AUTHENTICATION_FAILED,
            "reset configuration has no contract model identity",
        ) from error


def _initialization_record(authority: OptimizerResetAuthority) -> InitializationRecord:
    try:
        record = decode_initialization_record(
            authority.initialization_record_payload,
            expected_byte_count=authority.initialization_record_byte_count,
            expected_sha256=authority.initialization_record_digest,
        )
    except CanonicalReferenceError as error:
        raise ResetMaterialError(
            ResetMaterialErrorCode.INITIALIZATION_RECORD_AUTHENTICATION_FAILED,
            "reset initialization record bytes do not authenticate",
        ) from error
    if (
        record.model_sha256 != _model_identity(authority)
        or record.initial_state_tensorpack_or_null is None
    ):
        _refuse(
            ResetMaterialErrorCode.INITIALIZATION_LINEAGE_MISMATCH,
            "initialization lineage differs from the reset model or lacks initial optimizer state",
        )
    return record


def authenticate_reset_lineage(authority: ResetAuthorityFields) -> AuthenticatedResetLineage:
    """Snapshot the six authorities once and authenticate configuration and lineage."""

    snapshot = _snapshot_authority(authority)
    configuration = _training_configuration(snapshot)
    record = _initialization_record(snapshot)
    return AuthenticatedResetLineage(
        authority=snapshot,
        model_configuration=configuration.model_configuration,
        initialization_record=record,
        parameter_seed=int(record.parameter_seed[_SEED_PREFIX_LENGTH:], _HEXADECIMAL_RADIX),
    )


__all__ = [
    "AuthenticatedResetLineage",
    "OptimizerResetAuthority",
    "ResetAuthorityFields",
    "ResetMaterialError",
    "ResetMaterialErrorCode",
    "authenticate_reset_lineage",
]
