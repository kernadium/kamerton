"""Independent small diagnostic fixtures with no engine formula reuse."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Literal

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticInspection,
    DiagnosticLayerSignal,
    DiagnosticMetric,
    DiagnosticNeuronSignal,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
)

_ENGINE_IDENTITY = "1" * 64
_OPTIMIZER_IDENTITY = "2" * 64
_GENERATION = "3" * 64


def diagnostic_configuration(
    *,
    with_optimizer: bool = True,
    optimizer_variant: Literal["adamw32", "hybrid_blockwise_adamw8bit"] = "adamw32",
) -> ConfigurationRecord:
    """Return the smallest asymmetric one-block training configuration."""

    configuration = ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=2,
            model_width=2,
            intermediate_width=2,
            block_count=1,
            output_width=2,
            output_bias=False,
            rms_epsilon=1.0e-5,
        ),
        workload_configuration=WorkloadConfiguration(
            batch_size=2, loss_identity="mean_squared_error"
        ),
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(
            engine_id="python_jax",
            backend_id="gpu_jax",
            provider_id="project_owned_jax",
            configuration_id="diagnostic_test",
            target_id="gpu",
            device_id="hip_gpu0",
            master_dtype="fp32",
            compute_dtype="fp32",
            accumulation_dtype="fp32",
            storage_dtype="fp32",
            materialization_permission="none",
        ),
    )
    if not with_optimizer:
        return configuration
    return replace(
        configuration,
        optimizer_configuration=OptimizerConfiguration(
            optimizer_variant=optimizer_variant,
            learning_rate=0.01,
            beta_one=0.9,
            beta_two=0.999,
            optimizer_epsilon=1.0e-8,
            weight_decay=0.01,
            variant_payload=OptimizerVariantPayload(),
        ),
    )


def configuration_sha256(configuration: ConfigurationRecord) -> str:
    """Bind exact canonical configuration bytes independently of inspect."""

    return hashlib.sha256(serialize_configuration(configuration)).hexdigest()


def series(*values: float) -> DiagnosticNumericSeries:
    return DiagnosticNumericSeries(tuple(values))


def matrix(rows: int, columns: int, *values: float) -> DiagnosticNumericMatrix:
    return DiagnosticNumericMatrix(rows, columns, series(*values))


@dataclass(frozen=True, slots=True)
class FixedEngineSnapshot:
    """Complete read-only same-input engine evidence for formula tests."""

    configuration_sha256: str
    parameter_generation_id: str = _GENERATION
    snapshot_identity_sha256: str = _ENGINE_IDENTITY

    def parameter(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        plan = plan_parameter_shapes(diagnostic_configuration().model_configuration)
        if not 0 <= parameter_index < len(plan):
            return None
        extent = plan[parameter_index].shape.checked_element_count
        return DiagnosticNumericSeries((float(parameter_index + 1),) * extent)

    def parameter_gradient(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        values = self.parameter(parameter_index)
        return (
            None
            if values is None
            else DiagnosticNumericSeries((0.1 * (parameter_index + 1),) * len(values))
        )

    def per_sample_losses(self) -> DiagnosticNumericSeries | None:
        return series(0.25, 1.25)

    def neuron_signal(
        self,
        block_number: int,
        signal: DiagnosticNeuronSignal,
    ) -> DiagnosticNumericMatrix | None:
        if block_number != 0:
            return None
        if signal is DiagnosticNeuronSignal.ACTIVATION:
            return matrix(2, 2, 1.0, -2.0, 3.0, 0.0)
        if signal is DiagnosticNeuronSignal.GRADIENT:
            return matrix(2, 2, 0.5, -0.5, 1.5, -1.5)
        return matrix(2, 2, 2.0, -2.0, 0.0, 4.0)

    def layer_signal(
        self,
        layer_ordinal: int,
        signal: DiagnosticLayerSignal,
    ) -> DiagnosticNumericMatrix | None:
        if layer_ordinal not in (0, 1):
            return None
        if signal is DiagnosticLayerSignal.ACTIVATION_GRADIENT:
            return matrix(2, 2, 1.0, 0.0, 0.0, 1.0)
        return (
            matrix(2, 2, 3.0, 4.0, 0.0, 0.0)
            if layer_ordinal == 0
            else matrix(2, 2, 1.0, 2.0, 3.0, 4.0)
        )


@dataclass(frozen=True, slots=True)
class FixedOptimizerSnapshot:
    """Decoded AdamW32 state for independent diagnostic formula tests."""

    configuration_sha256: str
    parameter_generation_id: str = _GENERATION
    optimizer_variant_id: str = "adamw32"
    snapshot_identity_sha256: str = _OPTIMIZER_IDENTITY
    uses_blockwise_q8: bool = False

    def parameter_state(
        self,
        parameter_index: int,
    ) -> DiagnosticOptimizerParameterSnapshot | None:
        plan = plan_parameter_shapes(diagnostic_configuration().model_configuration)
        if not 0 <= parameter_index < len(plan):
            return None
        extent = plan[parameter_index].shape.checked_element_count
        zeros = DiagnosticNumericSeries((0.0,) * extent)
        ones = DiagnosticNumericSeries((1.0,) * extent)
        return DiagnosticOptimizerParameterSnapshot(
            zeros,
            zeros,
            ones,
            ones,
            self.uses_blockwise_q8,
        )

    def first_moment_codebook(self) -> DiagnosticNumericSeries | None:
        return DiagnosticNumericSeries(tuple((code - 128) / 127.0 for code in range(256)))


def metric(
    inspection: DiagnosticInspection,
    subject_identity: str,
    field_suffix: str,
) -> DiagnosticMetric:
    """Find one exact cell in an already complete report."""

    return next(
        item
        for item in inspection.metrics
        if item.subject_id.canonical_identity == subject_identity
        and item.field.field_id == f"diagnostics.raw.v1.{field_suffix}"
    )
