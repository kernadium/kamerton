"""One-shot device-to-host capture for diagnostics-owned read-only ports."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticInspectionRequest,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    ReadOnlyDiagnosticOptimizerSnapshot,
)
from kamerton_python_shared.diagnostics.raw.identities import (
    append_engine_parameters,
    append_engine_signals,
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

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine import ActivationCache, GradientRegistry, ParameterRegistry
from kamerton_triton.engine._configuration import reauthenticate_configuration
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.engine.parameters.gradient_registry import GradientRegistryEntry
from kamerton_triton.engine.parameters.parameter_registry import (
    ParameterRegistryEntry,
    reauthenticate_parameter_registry,
)
from kamerton_triton.kernels import KernelExecutionScope

from ._state_configuration import target_configuration

_MATRIX_RANK = 2


@dataclass(frozen=True, slots=True)
class DiagnosticRuntimeEvidence:
    """Optional retained tensors from one matching forward/backward execution."""

    batch_identity: str
    activation_cache: ActivationCache | None = None
    gated_activation_gradients: tuple[TensorView, ...] | None = None
    layer_activation_gradients: tuple[TensorView, ...] | None = None
    parameter_gradients: GradientRegistry | None = None
    per_sample_losses: TensorView | None = None


@dataclass(frozen=True, slots=True)
class _CapturedEngineSnapshot:
    """Immutable host snapshot implementing the diagnostics consumer port."""

    configuration_sha256: str
    parameter_generation_id: str
    snapshot_identity_sha256: str
    _parameters: tuple[DiagnosticNumericSeries, ...]
    _parameter_gradients: tuple[DiagnosticNumericSeries | None, ...]
    _per_sample_losses: DiagnosticNumericSeries | None
    _neuron_signals: tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...]
    _layer_signals: tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...]

    def parameter(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        return (
            self._parameters[parameter_index]
            if 0 <= parameter_index < len(self._parameters)
            else None
        )

    def parameter_gradient(self, parameter_index: int) -> DiagnosticNumericSeries | None:
        return (
            self._parameter_gradients[parameter_index]
            if 0 <= parameter_index < len(self._parameter_gradients)
            else None
        )

    def per_sample_losses(self) -> DiagnosticNumericSeries | None:
        return self._per_sample_losses

    def layer_signal(
        self, layer_ordinal: int, signal: DiagnosticLayerSignal
    ) -> DiagnosticNumericMatrix | None:
        return matching_signal(self._layer_signals, layer_ordinal, signal)

    def neuron_signal(
        self, block_number: int, signal: DiagnosticNeuronSignal
    ) -> DiagnosticNumericMatrix | None:
        return matching_signal(self._neuron_signals, block_number, signal)


def _capture_series(view: TensorView) -> DiagnosticNumericSeries:
    """Perform one bulk transfer, then convert only the immutable host snapshot."""

    if type(view) is not TensorView:
        raise DiagnosticError("diagnostic tensors must be exact admitted TensorViews")
    torch_backend.reauthenticate_view(view)
    if view.descriptor.element_dtype not in (ElementDataType.FP32, ElementDataType.BF16):
        raise DiagnosticError("diagnostic tensors require fp32 or bf16 storage")
    element_dtype = view.descriptor.element_dtype
    tensor = torch_backend.logical_tensor(view)
    try:
        storage = torch_backend.unsigned_storage_view(tensor.detach().contiguous(), element_dtype)
        values = _widened_values(storage.cpu().numpy().tobytes(order="C"), element_dtype)
    except (RuntimeError, TypeError, ValueError, struct.error) as error:
        raise DiagnosticError("diagnostic bulk snapshot transfer failed") from error
    return DiagnosticNumericSeries(values)


def _widened_values(payload: bytes, element_dtype: ElementDataType) -> tuple[float, ...]:
    """Widen exact binary32 or bfloat16 words to binary64 floats; widening never rounds."""

    if element_dtype is ElementDataType.BF16:
        # bfloat16 is the upper half of binary32, so the shifted word denotes the same value.
        payload = b"".join(
            struct.pack("<I", word << 16) for (word,) in struct.iter_unpack("<H", payload)
        )
    return tuple(value for (value,) in struct.iter_unpack("<f", payload))


def _capture_matrix(view: TensorView) -> DiagnosticNumericMatrix:
    if view.descriptor.rank != _MATRIX_RANK:
        raise DiagnosticError("diagnostic matrix evidence must have rank two")
    rows, columns = view.descriptor.shape_dimensions
    return DiagnosticNumericMatrix(rows, columns, _capture_series(view))


_gradient_signal_capture = GradientSignalCapture[
    ParameterRegistryEntry, GradientRegistryEntry, DiagnosticNumericSeries
](
    GradientRegistry,
    lambda parameter, gradient: gradient.name.canonical_name == parameter.name.canonical_name,
    lambda parameter, gradient: (
        gradient.tensor_view.descriptor.shape_dimensions == parameter.descriptor.shape.dimensions
    ),
    lambda gradient: _capture_series(gradient.tensor_view),
    DiagnosticError,
    (
        "diagnostic gradients belong to another graph generation",
        "diagnostic gradient inventory disagrees with graph plan",
    ),
)


def _capture_gradients(
    plan_length: int,
    parameters: ParameterRegistry,
    gradients: GradientRegistry | None,
) -> tuple[DiagnosticNumericSeries | None, ...]:
    return _gradient_signal_capture.capture(parameters, gradients, plan_length)


def _require_shape(matrix: DiagnosticNumericMatrix, shape: tuple[int, int], role: str) -> None:
    require_captured_matrix_shape(
        matrix, shape, DiagnosticError, f"diagnostic {role} shape disagrees with configuration"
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


def _capture_cache_signals(
    configuration: AdmittedConfiguration,
    cache: ActivationCache,
) -> tuple[
    tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...],
    tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...],
]:
    model = configuration.model_configuration
    # Preserve Triton's per-field workload read; JAX's native path snapshots it once.
    shapes = (
        lambda: (configuration.require_workload().batch_size, model.intermediate_width),
        lambda: (configuration.require_workload().batch_size, model.model_width),
    )
    return _cache_signal_capture.capture(cache, shapes, model.block_count)


def _capture_runtime(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    evidence: DiagnosticRuntimeEvidence | None,
) -> tuple[
    str | None,
    DiagnosticNumericSeries | None,
    tuple[DiagnosticNumericSeries | None, ...],
    tuple[tuple[int, DiagnosticNeuronSignal, DiagnosticNumericMatrix], ...],
    tuple[tuple[int, DiagnosticLayerSignal, DiagnosticNumericMatrix], ...],
]:
    plan_length = len(parameters)
    if evidence is None or evidence.activation_cache is None:
        if evidence is not None and any(
            item is not None
            for item in (
                evidence.gated_activation_gradients,
                evidence.layer_activation_gradients,
                evidence.parameter_gradients,
                evidence.per_sample_losses,
            )
        ):
            raise DiagnosticError("diagnostic backward evidence requires its activation snapshot")
        return None, None, (None,) * plan_length, (), ()
    scope = KernelExecutionScope(evidence.batch_identity, parameters.parameter_generation_id)
    cache = require_activation_cache(
        evidence.activation_cache,
        configuration.configuration_sha256,
        scope,
        parameters,
    )
    neurons, layers = _capture_cache_signals(configuration, cache)
    gradients = _capture_gradients(plan_length, parameters, evidence.parameter_gradients)
    model = configuration.model_configuration
    neuron_list = list(neurons)
    if evidence.gated_activation_gradients is not None:
        if len(evidence.gated_activation_gradients) != model.block_count:
            raise DiagnosticError("diagnostic neuron-gradient inventory is incomplete")
        for block, view in enumerate(evidence.gated_activation_gradients):
            matrix = _capture_matrix(view)
            _require_shape(
                matrix,
                (configuration.require_workload().batch_size, model.intermediate_width),
                "neuron gradient",
            )
            neuron_list.append((block, DiagnosticNeuronSignal.GRADIENT, matrix))
    layer_list = list(layers)
    if evidence.layer_activation_gradients is not None:
        if len(evidence.layer_activation_gradients) != model.block_count + 1:
            raise DiagnosticError("diagnostic layer-gradient inventory is incomplete")
        for layer, view in enumerate(evidence.layer_activation_gradients):
            matrix = _capture_matrix(view)
            width = model.output_width if layer == model.block_count else model.model_width
            _require_shape(
                matrix, (configuration.require_workload().batch_size, width), "layer gradient"
            )
            layer_list.append((layer, DiagnosticLayerSignal.ACTIVATION_GRADIENT, matrix))
    losses = (
        None if evidence.per_sample_losses is None else _capture_series(evidence.per_sample_losses)
    )
    if losses is not None and len(losses) != configuration.require_workload().batch_size:
        raise DiagnosticError("diagnostic per-sample losses disagree with configured batch")
    return evidence.batch_identity, losses, gradients, tuple(neuron_list), tuple(layer_list)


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


def _snapshot_identity(material: _SnapshotMaterial) -> str:
    digest = hashlib.sha256()
    for value in (
        "kamerton.triton-diagnostic-engine-snapshot/v1",
        material.configuration_sha256,
        material.generation,
        material.batch_identity or "no_runtime_batch",
    ):
        append_text(digest, value)
    append_engine_parameters(digest, material.parameters, material.gradients, material.losses)
    append_engine_signals(digest, "neuron", material.neurons)
    append_engine_signals(digest, "layer", material.layers)
    return digest.hexdigest()


def capture_diagnostic_inspection_request(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    runtime_evidence: DiagnosticRuntimeEvidence | None = None,
    optimizer_snapshot: ReadOnlyDiagnosticOptimizerSnapshot | None = None,
) -> DiagnosticInspectionRequest:
    """Capture all requested device evidence once, then publish an immutable request."""

    try:
        admitted = reauthenticate_configuration(configuration)
        plan = plan_parameter_shapes(admitted.model_configuration)
        views = reauthenticate_parameter_registry(parameters, plan)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise DiagnosticError("diagnostic engine snapshot authority is invalid") from error
    captured_parameters = tuple(_capture_series(view) for view in views)
    batch, losses, gradients, neurons, layers = _capture_runtime(
        admitted, parameters, runtime_evidence
    )
    identity = _snapshot_identity(
        _SnapshotMaterial(
            admitted.configuration_sha256,
            parameters.parameter_generation_id,
            batch,
            captured_parameters,
            gradients,
            losses,
            neurons,
            layers,
        )
    )
    engine = _CapturedEngineSnapshot(
        admitted.configuration_sha256,
        parameters.parameter_generation_id,
        identity,
        captured_parameters,
        gradients,
        losses,
        neurons,
        layers,
    )
    return DiagnosticInspectionRequest(target_configuration(admitted), engine, optimizer_snapshot)
