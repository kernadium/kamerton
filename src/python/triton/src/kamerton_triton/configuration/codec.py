"""Authenticated, closed-schema configuration admission over kamerton_canonical.configuration."""

from __future__ import annotations

import hashlib
from collections.abc import Buffer
from dataclasses import dataclass
from typing import ClassVar

from kamerton_canonical.configuration import (
    ConfigurationError,
)
from kamerton_canonical.configuration import (
    ConfigurationRecord as CanonicalConfigurationRecord,
)
from kamerton_canonical.configuration import (
    parse_configuration as canonical_parse_configuration,
)
from kamerton_canonical.configuration import (
    serialize_configuration as canonical_serialize_configuration,
)
from kamerton_canonical.configuration import (
    validate_configuration as canonical_validate_configuration,
)

from .identities import LossIdentity, NumericDataType, OptimizerVariant
from .records import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)

_CONTRACT_ID = "kamerton:configuration:1.0"
_MAXIMUM_UNSIGNED_64 = (1 << 64) - 1


def _from_canonical(canonical: CanonicalConfigurationRecord) -> ConfigurationRecord:
    model = ModelConfiguration(
        canonical.model_configuration.input_width,
        canonical.model_configuration.model_width,
        canonical.model_configuration.intermediate_width,
        canonical.model_configuration.block_count,
        canonical.model_configuration.output_width,
        canonical.model_configuration.output_bias,
        canonical.model_configuration.rms_epsilon,
    )
    canonical_optimizer = canonical.optimizer_configuration
    if canonical_optimizer is None:
        optimizer = None
    else:
        try:
            variant = OptimizerVariant(canonical_optimizer.optimizer_variant)
        except ValueError as error:
            raise ConfigurationError("optimizer_variant is outside the closed registry") from error
        optimizer = OptimizerConfiguration(
            variant,
            canonical_optimizer.learning_rate,
            canonical_optimizer.beta_one,
            canonical_optimizer.beta_two,
            canonical_optimizer.optimizer_epsilon,
            canonical_optimizer.weight_decay,
        )
    canonical_execution = canonical.execution_configuration
    execution = ExecutionConfiguration(
        canonical_execution.engine_id,
        canonical_execution.backend_id,
        canonical_execution.provider_id,
        canonical_execution.configuration_id,
        canonical_execution.target_id,
        canonical_execution.device_id,
        NumericDataType(canonical_execution.master_dtype),
        NumericDataType(canonical_execution.compute_dtype),
        NumericDataType(canonical_execution.accumulation_dtype),
        NumericDataType(canonical_execution.storage_dtype),
        canonical_execution.materialization_permission,
    )
    canonical_workload = canonical.workload_configuration
    workload = (
        None
        if canonical_workload is None
        else WorkloadConfiguration(
            canonical_workload.batch_size,
            None
            if canonical_workload.loss_identity is None
            else LossIdentity(canonical_workload.loss_identity),
        )
    )
    return ConfigurationRecord(model, optimizer, execution, workload)


def serialize_configuration(record: ConfigurationRecord) -> bytes:
    """Serialize one typed configuration in frozen canonical field order."""

    if type(record) is not ConfigurationRecord:
        raise ConfigurationError("configuration record is not admitted")
    return canonical_serialize_configuration(record._to_canonical())


def _snapshot(serialized: Buffer) -> bytes:
    try:
        return bytes(memoryview(serialized))
    except TypeError as error:
        raise ConfigurationError("configuration input must expose a byte buffer") from error


@dataclass(frozen=True, slots=True)
class AdmittedConfiguration:
    """Owned authenticated bytes and their typed, immutable interpretation."""

    contract_id: ClassVar[str] = _CONTRACT_ID
    _record: ConfigurationRecord
    _canonical_bytes: bytes
    configuration_sha256: str

    @property
    def byte_count(self) -> int:
        return len(self._canonical_bytes)

    @property
    def model_configuration(self) -> ModelConfiguration:
        return self._record.model_configuration

    @property
    def optimizer_configuration(self) -> OptimizerConfiguration | None:
        return self._record.optimizer_configuration

    @property
    def workload_configuration(self) -> WorkloadConfiguration | None:
        return self._record.workload_configuration

    def require_workload(self, *, loss_required: bool = False) -> WorkloadConfiguration:
        """Require explicit workload authority for a batched or loss operation."""

        workload = self.workload_configuration
        if workload is None or (loss_required and workload.loss_identity is None):
            raise ConfigurationError("operation requires an explicit workload and selected loss")
        return workload

    @property
    def execution_configuration(self) -> ExecutionConfiguration:
        return self._record.execution_configuration

    def serialize(self) -> bytes:
        serialized = serialize_configuration(self._record)
        if serialized != self._canonical_bytes:
            raise ConfigurationError(
                "configuration typed values no longer reproduce authenticated bytes"
            )
        return serialized


def parse_configuration(
    serialized: Buffer, *, expected_byte_count: int, expected_sha256: str
) -> AdmittedConfiguration:
    """Authenticate and parse one canonical configuration into owned immutable state."""

    snapshot = _snapshot(serialized)
    if type(expected_byte_count) is not int or not 0 <= expected_byte_count <= _MAXIMUM_UNSIGNED_64:
        raise ConfigurationError("configuration byte count mismatch")
    parsed = canonical_parse_configuration(
        snapshot,
        expected_byte_count=expected_byte_count,
        expected_sha256=expected_sha256,
    )
    record = _from_canonical(canonical_validate_configuration(parsed))
    if serialize_configuration(record) != snapshot:
        raise ConfigurationError("configuration typed values do not reproduce authenticated bytes")
    return AdmittedConfiguration(record, snapshot, hashlib.sha256(snapshot).hexdigest())


def validate_configuration(parsed_configuration: object) -> ConfigurationRecord:
    """Reauthenticate one parsed configuration and publish a fresh typed record."""

    if type(parsed_configuration) is not AdmittedConfiguration:
        raise ConfigurationError("configuration must come from parse_configuration")
    payload = parsed_configuration.serialize()
    parsed = canonical_parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    return _from_canonical(canonical_validate_configuration(parsed))
