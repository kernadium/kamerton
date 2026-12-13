"""Small authenticated diagnostics fixtures with independent asymmetric values."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from kamerton_python_shared.diagnostics.raw import (
    DiagnosticInspectionRequest,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationRecord,
    ExecutionConfiguration,
    LossIdentity,
    ModelConfiguration,
    NumericDataType,
    OptimizerConfiguration,
    OptimizerVariant,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    WorkloadConfiguration,
    parse_configuration,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_triton.runner._state_configuration import target_configuration

ENGINE_SNAPSHOT_SHA256 = "a" * 64
OPTIMIZER_SNAPSHOT_SHA256 = "b" * 64
PARAMETER_GENERATION_ID = "c" * 64


def diagnostic_configuration(
    *,
    input_width: int = 2,
    intermediate_width: int = 2,
    loss_identity: LossIdentity = LossIdentity.MEAN_SQUARED_ERROR,
) -> AdmittedConfiguration:
    """Build one authenticated FP32 training configuration."""

    model = ModelConfiguration(
        input_width=input_width,
        model_width=2,
        intermediate_width=intermediate_width,
        block_count=1,
        output_width=2,
        output_bias=False,
        rms_epsilon=1.0e-6,
    )
    optimizer = OptimizerConfiguration(
        optimizer_variant=OptimizerVariant.ADAMW32,
        learning_rate=0.5,
        beta_one=0.0,
        beta_two=0.0,
        optimizer_epsilon=1.0,
        weight_decay=0.0,
    )
    execution = ExecutionConfiguration(
        engine_id="triton",
        backend_id="torch_rocm",
        provider_id="project_triton",
        configuration_id="diagnostic_test",
        target_id="gfx1151",
        device_id="test_gpu",
        master_data_type=NumericDataType.FP32,
        compute_data_type=NumericDataType.FP32,
        accumulation_data_type=NumericDataType.FP32,
        storage_data_type=NumericDataType.FP32,
        materialization_permission="forbid",
    )
    payload = serialize_configuration(
        ConfigurationRecord(model, optimizer, execution, WorkloadConfiguration(3, loss_identity))
    )
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _series(values: tuple[float, ...]) -> DiagnosticNumericSeries:
    return DiagnosticNumericSeries(values)


def _matrix(values: tuple[float, ...]) -> DiagnosticNumericMatrix:
    return DiagnosticNumericMatrix(3, 2, _series(values))


def _zeros(plan: ParameterShapePlan) -> list[DiagnosticNumericSeries]:
    return [_series((0.0,) * item.shape.checked_element_count) for item in plan]


def _sparse(
    descriptor: ParameterShapeDescriptor,
    *entries: tuple[int, float],
) -> DiagnosticNumericSeries:
    values = [0.0] * descriptor.shape.checked_element_count
    for index, value in entries:
        values[index] = value
    return _series(tuple(values))


@dataclass(frozen=True, slots=True)
class FixedEngineSnapshot:
    """Direct immutable read-only engine snapshot test port."""

    configuration_sha256: str
    parameters: tuple[DiagnosticNumericSeries, ...]
    gradients: tuple[DiagnosticNumericSeries, ...]
    losses: DiagnosticNumericSeries
    parameter_generation_id: str = PARAMETER_GENERATION_ID
    snapshot_identity_sha256: str = ENGINE_SNAPSHOT_SHA256

    def parameter(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        return (
            self.parameters[parameter_index]
            if 0 <= parameter_index < len(self.parameters)
            else None
        )

    def parameter_gradient(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        return (
            self.gradients[parameter_index] if 0 <= parameter_index < len(self.gradients) else None
        )

    def per_sample_losses(self) -> DiagnosticNumericSeries | None:
        return self.losses

    def neuron_signal(
        self, block_number: int, signal: DiagnosticNeuronSignal
    ) -> DiagnosticNumericMatrix | None:
        if block_number != 0:
            return None
        return {
            DiagnosticNeuronSignal.ACTIVATION: _matrix((1.0, 0.0, 0.0, 0.0, 3.0, 0.0)),
            DiagnosticNeuronSignal.GRADIENT: _matrix((2.0, 1.0, -2.0, 0.0, 1.0, -1.0)),
            DiagnosticNeuronSignal.GATE_PREACTIVATION: _matrix(
                (10.0, -10.0, 10.0, -10.0, 10.0, -10.0)
            ),
        }[signal]

    def layer_signal(
        self, layer_ordinal: int, signal: DiagnosticLayerSignal
    ) -> DiagnosticNumericMatrix | None:
        return {
            (0, DiagnosticLayerSignal.ACTIVATION): _matrix((3.0, 4.0, 0.0, 0.0, 0.0, 0.0)),
            (0, DiagnosticLayerSignal.ACTIVATION_GRADIENT): _matrix((0.0, 0.0, 6.0, 8.0, 0.0, 0.0)),
            (1, DiagnosticLayerSignal.ACTIVATION): _matrix((1.0,) * 6),
            (1, DiagnosticLayerSignal.ACTIVATION_GRADIENT): _matrix((2.0,) * 6),
        }.get((layer_ordinal, signal))


@dataclass(frozen=True, slots=True)
class FixedOptimizerSnapshot:
    """Direct immutable read-only AdamW evidence test port."""

    configuration_sha256: str
    states: tuple[DiagnosticOptimizerParameterSnapshot, ...]
    parameter_generation_id: str = PARAMETER_GENERATION_ID
    snapshot_identity_sha256: str = OPTIMIZER_SNAPSHOT_SHA256
    optimizer_variant_id: str = "adamw32"

    def first_moment_codebook(self) -> DiagnosticNumericSeries | None:
        return None

    def parameter_state(self, parameter_index: int) -> DiagnosticOptimizerParameterSnapshot | None:
        return self.states[parameter_index] if 0 <= parameter_index < len(self.states) else None


def inspection_request(
    loss_identity: LossIdentity = LossIdentity.MEAN_SQUARED_ERROR,
) -> DiagnosticInspectionRequest:
    """Create complete asymmetric engine/AdamW snapshots for every non-q8 formula."""

    configuration = diagnostic_configuration(loss_identity=loss_identity)
    plan = plan_parameter_shapes(configuration.model_configuration)
    parameters = _zeros(plan)
    parameters[0] = _sparse(plan[0], (0, 3.0), (1, -4.0))
    parameters[2] = _sparse(plan[2], (0, 3.0), (1, 4.0))
    parameters[4] = _sparse(plan[4], (0, 3.0), (2, 4.0))
    parameters[6] = _sparse(plan[6], (0, 1.0), (1, 2.0))
    gradients = _zeros(plan)
    gradients[0] = _sparse(plan[0], (0, 1.0), (1, -3.0))
    gradients[2] = _sparse(plan[2], (0, 1.0))
    gradients[6] = _sparse(plan[6], (0, 1.0))
    first_moments = _zeros(plan)
    second_moments = _zeros(plan)
    first_moments[0] = _sparse(plan[0], (0, 1.0), (1, 2.0), (2, 2.0))
    second_moments[0] = _sparse(plan[0], (0, 4.0))
    states = tuple(
        DiagnosticOptimizerParameterSnapshot(
            first_moments[index],
            second_moments[index],
            _series((1.0,) * descriptor.shape.checked_element_count),
            _series((1.0,) * descriptor.shape.checked_element_count),
            False,
        )
        for index, descriptor in enumerate(plan)
    )
    losses = _series(
        (1.0, 2.0, 4.0) if loss_identity is LossIdentity.MEAN_SQUARED_ERROR else (4.0, 1.0, 2.0)
    )
    return DiagnosticInspectionRequest(
        target_configuration(configuration),
        FixedEngineSnapshot(
            configuration.configuration_sha256, tuple(parameters), tuple(gradients), losses
        ),
        FixedOptimizerSnapshot(configuration.configuration_sha256, states),
    )
