"""Closed immutable NAMESPACE-001 configuration records."""

import re
from dataclasses import dataclass
from typing import Final, Literal, final

from .errors import ConfigurationError
from .model import ModelConfiguration, _revalidate_model_configuration
from .optimizer import OptimizerConfiguration, _revalidate_optimizer_configuration
from .workload import WorkloadConfiguration, _revalidate_workload_configuration

CONFIGURATION_CONTRACT_ID: Final = "kamerton:configuration:1.0"

type ConfigurationContractIdentity = Literal["kamerton:configuration:1.0"]
type NumericDtype = Literal["fp16", "bf16", "fp32", "fp64"]

_IDENTIFIER: Final = re.compile(r"[a-z][a-z0-9_]*(?:[.-][a-z0-9_]+)*\Z", flags=re.ASCII)
_NUMERIC_DTYPES: Final = frozenset({"bf16", "fp16", "fp32", "fp64"})


def _require_identifier(value: object, role: str) -> None:
    if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
        raise ConfigurationError(f"{role} must be a registered ASCII identifier")


def _require_numeric_dtypes(values: tuple[object, ...]) -> None:
    if any(type(value) is not str or value not in _NUMERIC_DTYPES for value in values):
        raise ConfigurationError("execution dtype is outside NUMERICS-001")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionConfiguration:
    """Carry every explicit engine-neutral or engine-bound execution field."""

    engine_id: str
    backend_id: str
    provider_id: str
    configuration_id: str
    target_id: str
    device_id: str
    master_dtype: NumericDtype
    compute_dtype: NumericDtype
    accumulation_dtype: NumericDtype
    storage_dtype: NumericDtype
    materialization_permission: str

    def __post_init__(self) -> None:
        for role, value in (
            ("engine_id", self.engine_id),
            ("backend_id", self.backend_id),
            ("provider_id", self.provider_id),
            ("configuration_id", self.configuration_id),
            ("target_id", self.target_id),
            ("device_id", self.device_id),
            ("materialization_permission", self.materialization_permission),
        ):
            _require_identifier(value, role)
        dtype_values = (
            self.master_dtype,
            self.compute_dtype,
            self.accumulation_dtype,
            self.storage_dtype,
        )
        _require_numeric_dtypes(dtype_values)
        if self.master_dtype != "fp32":
            raise ConfigurationError("master_dtype must be fp32")
        if self.compute_dtype == "fp64" or self.storage_dtype == "fp64":
            raise ConfigurationError("compute and storage dtype cannot be fp64")
        if self.accumulation_dtype not in ("fp32", "fp64"):
            raise ConfigurationError("accumulation_dtype must be fp32 or fp64")


def _revalidate_execution_configuration(value: object) -> ExecutionConfiguration:
    """Return a fresh validated snapshot of one exact current execution value."""

    if type(value) is not ExecutionConfiguration:
        raise ConfigurationError("execution_configuration must be an exact ExecutionConfiguration")
    candidate = value
    try:
        return ExecutionConfiguration(
            engine_id=candidate.engine_id,
            backend_id=candidate.backend_id,
            provider_id=candidate.provider_id,
            configuration_id=candidate.configuration_id,
            target_id=candidate.target_id,
            device_id=candidate.device_id,
            master_dtype=candidate.master_dtype,
            compute_dtype=candidate.compute_dtype,
            accumulation_dtype=candidate.accumulation_dtype,
            storage_dtype=candidate.storage_dtype,
            materialization_permission=candidate.materialization_permission,
        )
    except AttributeError as error:
        raise ConfigurationError(
            "execution_configuration is an incomplete forged exact-type value"
        ) from error


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ConfigurationRecord:
    """Compose one explicit graph-only or training configuration branch."""

    contract_id: ConfigurationContractIdentity
    model_configuration: ModelConfiguration
    workload_configuration: WorkloadConfiguration | None
    optimizer_configuration: OptimizerConfiguration | None
    execution_configuration: ExecutionConfiguration

    def __post_init__(self) -> None:
        if type(self.contract_id) is not str or self.contract_id != CONFIGURATION_CONTRACT_ID:
            raise ConfigurationError("configuration contract_id is unsupported")
        model_configuration = _revalidate_model_configuration(self.model_configuration)
        workload_configuration = self.workload_configuration
        if workload_configuration is not None:
            workload_configuration = _revalidate_workload_configuration(workload_configuration)
        optimizer_configuration = self.optimizer_configuration
        if optimizer_configuration is not None:
            optimizer_configuration = _revalidate_optimizer_configuration(optimizer_configuration)
        execution_configuration = _revalidate_execution_configuration(self.execution_configuration)
        object.__setattr__(self, "model_configuration", model_configuration)
        object.__setattr__(self, "workload_configuration", workload_configuration)
        object.__setattr__(self, "optimizer_configuration", optimizer_configuration)
        object.__setattr__(self, "execution_configuration", execution_configuration)


def _revalidate_configuration_record(value: object) -> ConfigurationRecord:
    """Return a fresh validated snapshot of one exact current complete record."""

    if type(value) is not ConfigurationRecord:
        raise ConfigurationError("configuration record must use its exact type")
    candidate = value
    try:
        return ConfigurationRecord(
            contract_id=candidate.contract_id,
            model_configuration=candidate.model_configuration,
            workload_configuration=candidate.workload_configuration,
            optimizer_configuration=candidate.optimizer_configuration,
            execution_configuration=candidate.execution_configuration,
        )
    except AttributeError as error:
        raise ConfigurationError(
            "configuration record is an incomplete forged exact-type value"
        ) from error


__all__ = [
    "CONFIGURATION_CONTRACT_ID",
    "ConfigurationRecord",
    "ExecutionConfiguration",
]
