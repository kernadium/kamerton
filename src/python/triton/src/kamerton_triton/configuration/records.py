"""Immutable typed configuration values backed by kamerton_canonical.configuration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from kamerton_canonical.configuration import (
    ConfigurationError,
    OptimizerVariantPayload,
)
from kamerton_canonical.configuration import (
    ConfigurationRecord as CanonicalConfigurationRecord,
)
from kamerton_canonical.configuration import (
    ExecutionConfiguration as CanonicalExecutionConfiguration,
)
from kamerton_canonical.configuration import (
    ModelConfiguration as CanonicalModelConfiguration,
)
from kamerton_canonical.configuration import (
    OptimizerConfiguration as CanonicalOptimizerConfiguration,
)
from kamerton_canonical.configuration import (
    OptimizerVariant as CanonicalOptimizerVariant,
)
from kamerton_canonical.configuration import (
    WorkloadConfiguration as CanonicalWorkloadConfiguration,
)

from .identities import LossIdentity, NumericDataType, OptimizerVariant

_CONTRACT_ID: Literal["kamerton:configuration:1.0"] = "kamerton:configuration:1.0"
type _CanonicalLoss = Literal["mean_squared_error", "softmax_cross_entropy"]
type _CanonicalDtype = Literal["fp16", "bf16", "fp32", "fp64"]

_LOSS_LITERALS: dict[LossIdentity, _CanonicalLoss] = {
    LossIdentity.MEAN_SQUARED_ERROR: "mean_squared_error",
    LossIdentity.SOFTMAX_CROSS_ENTROPY: "softmax_cross_entropy",
}
_DTYPE_LITERALS: dict[NumericDataType, _CanonicalDtype] = {
    NumericDataType.FP16: "fp16",
    NumericDataType.BF16: "bf16",
    NumericDataType.FP32: "fp32",
    NumericDataType.FP64: "fp64",
}
_VARIANT_LITERALS: dict[OptimizerVariant, CanonicalOptimizerVariant] = {
    OptimizerVariant.ADAMW32: "adamw32",
    OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT: "hybrid_blockwise_adamw8bit",
}


def _require_exact_enum[Identity: Enum](
    value: Identity, expected_type: type[Identity], role: str
) -> Identity:
    if type(value) is not expected_type:
        raise ConfigurationError(f"{role} is outside the closed registry")
    return value


@dataclass(frozen=True, slots=True)
class ModelConfiguration:
    """Frozen seven-field residual-MLP model identity."""

    input_width: int
    model_width: int
    intermediate_width: int
    block_count: int
    output_width: int
    output_bias: bool
    rms_epsilon: float

    def __post_init__(self) -> None:
        self._to_canonical()

    def _to_canonical(self) -> CanonicalModelConfiguration:
        return CanonicalModelConfiguration(
            input_width=self.input_width,
            model_width=self.model_width,
            intermediate_width=self.intermediate_width,
            block_count=self.block_count,
            output_width=self.output_width,
            output_bias=self.output_bias,
            rms_epsilon=self.rms_epsilon,
        )


@dataclass(frozen=True, slots=True)
class WorkloadConfiguration:
    """One explicit batch and optional loss, independent of model identity."""

    batch_size: int
    loss_identity: LossIdentity | None

    def __post_init__(self) -> None:
        self._to_canonical()

    def _to_canonical(self) -> CanonicalWorkloadConfiguration:
        loss = (
            None
            if self.loss_identity is None
            else _LOSS_LITERALS[
                _require_exact_enum(self.loss_identity, LossIdentity, "loss_identity")
            ]
        )
        return CanonicalWorkloadConfiguration(batch_size=self.batch_size, loss_identity=loss)


@dataclass(frozen=True, slots=True)
class OptimizerConfiguration:
    """Optimizer identity with all arithmetic parameters materialized as binary32."""

    optimizer_variant: OptimizerVariant
    learning_rate: float
    beta_one: float
    beta_two: float
    optimizer_epsilon: float
    weight_decay: float

    def __post_init__(self) -> None:
        canonical = self._to_canonical()
        object.__setattr__(self, "learning_rate", canonical.learning_rate)
        object.__setattr__(self, "beta_one", canonical.beta_one)
        object.__setattr__(self, "beta_two", canonical.beta_two)
        object.__setattr__(self, "optimizer_epsilon", canonical.optimizer_epsilon)
        object.__setattr__(self, "weight_decay", canonical.weight_decay)

    def _to_canonical(self) -> CanonicalOptimizerConfiguration:
        variant = _VARIANT_LITERALS[
            _require_exact_enum(self.optimizer_variant, OptimizerVariant, "optimizer_variant")
        ]
        return CanonicalOptimizerConfiguration(
            optimizer_variant=variant,
            learning_rate=self.learning_rate,
            beta_one=self.beta_one,
            beta_two=self.beta_two,
            optimizer_epsilon=self.optimizer_epsilon,
            weight_decay=self.weight_decay,
            variant_payload=OptimizerVariantPayload(),
        )


@dataclass(frozen=True, slots=True)
class ExecutionConfiguration:
    """Closed execution identity and precision tuple."""

    engine_id: str
    backend_id: str
    provider_id: str
    configuration_id: str
    target_id: str
    device_id: str
    master_data_type: NumericDataType
    compute_data_type: NumericDataType
    accumulation_data_type: NumericDataType
    storage_data_type: NumericDataType
    materialization_permission: str

    def __post_init__(self) -> None:
        self._to_canonical()

    def _to_canonical(self) -> CanonicalExecutionConfiguration:
        master = _DTYPE_LITERALS[
            _require_exact_enum(self.master_data_type, NumericDataType, "master_dtype")
        ]
        compute = _DTYPE_LITERALS[
            _require_exact_enum(self.compute_data_type, NumericDataType, "compute_dtype")
        ]
        accumulation = _DTYPE_LITERALS[
            _require_exact_enum(self.accumulation_data_type, NumericDataType, "accumulation_dtype")
        ]
        storage = _DTYPE_LITERALS[
            _require_exact_enum(self.storage_data_type, NumericDataType, "storage_dtype")
        ]
        return CanonicalExecutionConfiguration(
            engine_id=self.engine_id,
            backend_id=self.backend_id,
            provider_id=self.provider_id,
            configuration_id=self.configuration_id,
            target_id=self.target_id,
            device_id=self.device_id,
            master_dtype=master,
            compute_dtype=compute,
            accumulation_dtype=accumulation,
            storage_dtype=storage,
            materialization_permission=self.materialization_permission,
        )


@dataclass(frozen=True, slots=True)
class ConfigurationRecord:
    """One semantically validated configuration document."""

    model_configuration: ModelConfiguration
    optimizer_configuration: OptimizerConfiguration | None
    execution_configuration: ExecutionConfiguration
    workload_configuration: WorkloadConfiguration | None

    def __post_init__(self) -> None:
        self._to_canonical()

    def _to_canonical(self) -> CanonicalConfigurationRecord:
        if type(self.model_configuration) is not ModelConfiguration:
            raise ConfigurationError("model_configuration is not admitted")
        if (
            self.optimizer_configuration is not None
            and type(self.optimizer_configuration) is not OptimizerConfiguration
        ):
            raise ConfigurationError("optimizer_configuration is not admitted")
        if type(self.execution_configuration) is not ExecutionConfiguration:
            raise ConfigurationError("execution_configuration is not admitted")
        if (
            self.workload_configuration is not None
            and type(self.workload_configuration) is not WorkloadConfiguration
        ):
            raise ConfigurationError("workload_configuration is not admitted")
        return CanonicalConfigurationRecord(
            contract_id=_CONTRACT_ID,
            model_configuration=self.model_configuration._to_canonical(),
            workload_configuration=(
                None
                if self.workload_configuration is None
                else self.workload_configuration._to_canonical()
            ),
            optimizer_configuration=(
                None
                if self.optimizer_configuration is None
                else self.optimizer_configuration._to_canonical()
            ),
            execution_configuration=self.execution_configuration._to_canonical(),
        )
