"""Bulk JAX-device snapshot adaptation at the explicit inspection boundary."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticInspectionRequest,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    ReadOnlyDiagnosticOptimizerSnapshot,
)
from kamerton_python_shared.diagnostics.raw.configuration_auth import require_workload
from kamerton_python_shared.diagnostics.raw.identities import (
    append_engine_parameters,
    append_engine_signals,
    append_matrix,
    append_text,
)
from kamerton_python_shared.diagnostics.raw.native_capture_projection import (
    CacheSignalCapture,
    GradientSignalCapture,
    require_captured_matrix_shape,
)
from kamerton_python_shared.diagnostics.raw.snapshot_values import (
    EngineSnapshotMaterialFields,
    matching_signal,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_jax.data_type import ElementDataType, TensorView, TensorViewError
from kamerton_jax.engine import ActivationCache, GradientRegistry, ParameterRegistry
from kamerton_jax.engine._configuration import (
    ConfigurationAuthenticationError,
    reauthenticate_configuration,
)
from kamerton_jax.engine.cache.activation_cache import require_activation_cache
from kamerton_jax.engine.parameters.gradient_registry import GradientRegistryEntry
from kamerton_jax.engine.parameters.parameter_registry import (
    ParameterRegistryAuthenticationError,
    ParameterRegistryEntry,
    reauthenticate_parameter_registry,
)

_MATRIX_RANK = 2


@dataclass(frozen=True, slots=True)
class DiagnosticRuntimeEvidence:
    """Optional retained tensors from one matching graph invocation."""

    batch_identity: str
    activation_cache: ActivationCache | None = None
    gated_activation_gradients: tuple[TensorView, ...] | None = None
    layer_activation_gradients: tuple[TensorView, ...] | None = None
    parameter_gradients: GradientRegistry | None = None
    per_sample_losses: TensorView | None = None
    output_gradient: TensorView | None = None


@dataclass(frozen=True, slots=True)
class _EngineSnapshot:
    """Immutable host values implementing the consumer-owned evidence port."""

    configuration_sha256: str
    parameter_generation_id: str
    snapshot_identity_sha256: str
    _parameters: tuple[DiagnosticNumericSeries, ...]
    _gradients: tuple[DiagnosticNumericSeries | None, ...]
    _losses: DiagnosticNumericSeries | None
    _neurons: tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...]
    _layers: tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...]
    _aligned_final_layer_gradient: DiagnosticNumericMatrix | None = None

    def parameter(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        return self._at(self._parameters, parameter_index)

    def parameter_gradient(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        return self._at(self._gradients, parameter_index)

    def per_sample_losses(self) -> DiagnosticNumericSeries | None:
        return self._losses

    def neuron_signal(
        self,
        block_number: int,
        signal: DiagnosticNeuronSignal,
    ) -> DiagnosticNumericMatrix | None:
        return matching_signal(self._neurons, block_number, signal)

    def layer_signal(
        self,
        layer_ordinal: int,
        signal: DiagnosticLayerSignal,
    ) -> DiagnosticNumericMatrix | None:
        return matching_signal(self._layers, layer_ordinal, signal)

    @staticmethod
    def _at(
        values: tuple[DiagnosticNumericSeries | None, ...],
        index: int,
    ) -> DiagnosticNumericSeries | None:
        return values[index] if type(index) is int and 0 <= index < len(values) else None


@dataclass(frozen=True, slots=True)
class _SnapshotMaterial(
    EngineSnapshotMaterialFields[
        DiagnosticNumericSeries,
        DiagnosticNeuronSignal,
        DiagnosticLayerSignal,
        DiagnosticNumericMatrix,
    ]
):
    """Native immutable material assembled from this engine's actual captures."""

    aligned_final_layer_gradient: DiagnosticNumericMatrix | None = None


def capture_diagnostic_inspection_request(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    runtime_evidence: DiagnosticRuntimeEvidence | None = None,
    optimizer_snapshot: ReadOnlyDiagnosticOptimizerSnapshot | None = None,
) -> DiagnosticInspectionRequest:
    """Bulk-copy each authenticated tensor once, then publish one immutable request."""

    try:
        admitted, configuration_sha256 = reauthenticate_configuration(configuration)
        plan = plan_parameter_shapes(admitted.model_configuration)
        parameter_views = reauthenticate_parameter_registry(parameters, plan)
    except (
        AttributeError,
        ConfigurationAuthenticationError,
        ParameterRegistryAuthenticationError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise DiagnosticError("diagnostic engine snapshot authority is invalid") from error
    captured_parameters = tuple(_capture_series(view) for view in parameter_views)
    batch, losses, gradients, neurons, layers, aligned_final_gradient = _capture_runtime(
        admitted,
        configuration_sha256,
        parameters,
        runtime_evidence,
    )
    material = _SnapshotMaterial(
        configuration_sha256,
        parameters.parameter_generation_id,
        batch,
        captured_parameters,
        gradients,
        losses,
        neurons,
        layers,
        aligned_final_gradient,
    )
    engine_snapshot = _EngineSnapshot(
        configuration_sha256,
        parameters.parameter_generation_id,
        _snapshot_identity(material),
        captured_parameters,
        gradients,
        losses,
        neurons,
        layers,
        aligned_final_gradient,
    )
    return DiagnosticInspectionRequest(admitted, engine_snapshot, optimizer_snapshot)


def _capture_series(view: TensorView) -> DiagnosticNumericSeries:
    if type(view) is not TensorView:
        raise DiagnosticError("diagnostic runtime values must be exact TensorViews")
    try:
        jax_backend.reauthenticate_view(view)
        if view.descriptor.element_dtype not in (ElementDataType.FP32, ElementDataType.BF16):
            raise DiagnosticError("diagnostic runtime values require fp32 or bf16 storage")
        host = np.asarray(jax_backend.copy_to_host(view), dtype=np.float64).reshape(-1)
        return DiagnosticNumericSeries(tuple(float(value) for value in host))
    except DiagnosticError:
        raise
    except (MemoryError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
        raise DiagnosticError("diagnostic bulk device snapshot failed") from error


def _capture_matrix(view: TensorView) -> DiagnosticNumericMatrix:
    if type(view) is not TensorView or view.descriptor.rank != _MATRIX_RANK:
        raise DiagnosticError("diagnostic matrix evidence must have rank two")
    rows, columns = view.descriptor.shape_dimensions
    return DiagnosticNumericMatrix(rows, columns, _capture_series(view))


def _capture_runtime(
    configuration: ConfigurationRecord,
    configuration_sha256: str,
    parameters: ParameterRegistry,
    evidence: DiagnosticRuntimeEvidence | None,
) -> tuple[
    str | None,
    DiagnosticNumericSeries | None,
    tuple[DiagnosticNumericSeries | None, ...],
    tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...],
    tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...],
    DiagnosticNumericMatrix | None,
]:
    empty_gradients: tuple[DiagnosticNumericSeries | None, ...] = (None,) * len(parameters)
    if evidence is None or evidence.activation_cache is None:
        if evidence is not None and any(
            value is not None
            for value in (
                evidence.gated_activation_gradients,
                evidence.layer_activation_gradients,
                evidence.parameter_gradients,
                evidence.per_sample_losses,
                evidence.output_gradient,
            )
        ):
            raise DiagnosticError("diagnostic runtime evidence requires its graph cache")
        return None, None, empty_gradients, (), (), None
    try:
        cache = require_activation_cache(
            evidence.activation_cache,
            configuration_sha256,
            parameters,
            evidence.batch_identity,
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise DiagnosticError("diagnostic activation snapshot is stale or mismatched") from error
    neurons, layers = _capture_cache(configuration, cache)
    gradients = _capture_gradients(parameters, evidence.parameter_gradients)
    neurons = _capture_neuron_gradients(configuration, evidence, neurons)
    layers, aligned_final_gradient = _capture_layer_gradients(configuration, evidence, layers)
    losses = (
        None if evidence.per_sample_losses is None else _capture_series(evidence.per_sample_losses)
    )
    if losses is not None and len(losses) != require_workload(configuration).batch_size:
        raise DiagnosticError("diagnostic per-sample losses differ from configured batch")
    return evidence.batch_identity, losses, gradients, neurons, layers, aligned_final_gradient


def _require_shape(
    matrix: DiagnosticNumericMatrix,
    expected: tuple[int, int],
    role: str,
) -> None:
    require_captured_matrix_shape(
        matrix, expected, DiagnosticError, f"diagnostic {role} shape differs from configuration"
    )


_cache_signal_capture = CacheSignalCapture[
    TensorView,
    DiagnosticNumericMatrix,
    DiagnosticNeuronSignal,
    DiagnosticLayerSignal,
](
    _capture_matrix,
    _require_shape,
    (
        (DiagnosticNeuronSignal.ACTIVATION, DiagnosticNeuronSignal.GATE_PREACTIVATION),
        DiagnosticLayerSignal.ACTIVATION,
    ),
)


def _capture_cache(
    configuration: ConfigurationRecord,
    cache: ActivationCache,
) -> tuple[
    tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...],
    tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...],
]:
    model = configuration.model_configuration
    workload = require_workload(configuration)
    shapes = (
        lambda: (workload.batch_size, model.intermediate_width),
        lambda: (workload.batch_size, model.model_width),
    )
    return _cache_signal_capture.capture(cache, shapes, model.block_count)


_gradient_signal_capture = GradientSignalCapture[
    ParameterRegistryEntry, GradientRegistryEntry, DiagnosticNumericSeries
](
    GradientRegistry,
    lambda parameter, gradient: gradient.name == parameter.name,
    lambda parameter, gradient: (
        gradient.tensor_view.descriptor.shape_dimensions == parameter.descriptor.shape.dimensions
    ),
    lambda gradient: _capture_series(gradient.tensor_view),
    DiagnosticError,
    (
        "diagnostic gradients belong to another parameter generation",
        "diagnostic gradient inventory differs from graph parameters",
    ),
)


def _capture_gradients(
    parameters: ParameterRegistry,
    gradients: GradientRegistry | None,
) -> tuple[DiagnosticNumericSeries | None, ...]:
    return _gradient_signal_capture.capture(parameters, gradients, len(parameters))


def _capture_neuron_gradients(
    configuration: ConfigurationRecord,
    evidence: DiagnosticRuntimeEvidence,
    captured: tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...],
) -> tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...]:
    views = evidence.gated_activation_gradients
    if views is None:
        return captured
    model = configuration.model_configuration
    workload = require_workload(configuration)
    if len(views) != model.block_count:
        raise DiagnosticError("diagnostic neuron-gradient inventory is incomplete")
    result = list(captured)
    for block, view in enumerate(views):
        matrix = _capture_matrix(view)
        _require_shape(matrix, (workload.batch_size, model.intermediate_width), "neuron gradient")
        result.append((block, DiagnosticNeuronSignal.GRADIENT, matrix))
    return tuple(result)


def _capture_layer_gradients(
    configuration: ConfigurationRecord,
    evidence: DiagnosticRuntimeEvidence,
    captured: tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...],
) -> tuple[
    tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...],
    DiagnosticNumericMatrix | None,
]:
    views = evidence.layer_activation_gradients
    model = configuration.model_configuration
    workload = require_workload(configuration)
    if views is not None and len(views) != model.block_count + 1:
        raise DiagnosticError("diagnostic layer-gradient inventory is incomplete")
    result = list(captured)
    aligned_final = None
    for layer, view in enumerate(views or ()):
        matrix = _capture_matrix(view)
        _require_shape(matrix, (workload.batch_size, model.model_width), "aligned layer gradient")
        if layer == model.block_count:
            aligned_final = matrix
        else:
            result.append((layer, DiagnosticLayerSignal.ACTIVATION_GRADIENT, matrix))
    # Preserve the inherited final pseudo-layer formula: its gradient evidence is
    # the separate output [B,O] gradient, never the aligned normalized [B,D] value.
    if evidence.output_gradient is not None:
        output = _capture_matrix(evidence.output_gradient)
        _require_shape(output, (workload.batch_size, model.output_width), "output gradient")
        result.append((model.block_count, DiagnosticLayerSignal.ACTIVATION_GRADIENT, output))
    return tuple(result), aligned_final


def _snapshot_identity(material: _SnapshotMaterial) -> str:
    digest = hashlib.sha256()
    for value in (
        "kamerton.jax-diagnostic-engine-snapshot/v1",
        material.configuration_sha256,
        material.generation,
        material.batch_identity or "no_runtime_batch",
    ):
        append_text(digest, value)
    append_engine_parameters(digest, material.parameters, material.gradients, material.losses)
    append_engine_signals(digest, "neuron", material.neurons)
    append_engine_signals(digest, "layer", material.layers)
    aligned_final = material.aligned_final_layer_gradient
    if aligned_final is not None:
        append_matrix(
            digest,
            "aligned_final_layer_gradient",
            aligned_final.row_count,
            aligned_final.column_count,
            aligned_final.values.values,
        )
    return digest.hexdigest()
