"""Per-layer norms and derived neuron-count diagnostics."""

from __future__ import annotations

import math
from enum import StrEnum

from kamerton_python_shared.configuration.metadata import ParameterDescriptor

from . import reductions
from .configuration_auth import require_workload
from .contracts import (
    DiagnosticRawNumbers,
    DiagnosticRawValue,
    DiagnosticUnavailableReasonCode,
)
from .errors import DiagnosticError
from .evaluation import (
    DiagnosticFormulaEvaluation,
    no_evidence,
    observe_combined,
    observe_engine,
)
from .snapshots import (
    DiagnosticFormulaRequest,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
    DiagnosticNumericMatrix,
)
from .weight_formulas import hypothetical_update


class _NeuronCountKind(StrEnum):
    DEAD = "dead"
    HIGH_ERROR = "high_error"
    SATURATED = "saturated"


def _single(
    request: DiagnosticFormulaRequest, value: float, *, combined: bool = False
) -> DiagnosticFormulaEvaluation:
    values = DiagnosticRawNumbers.bind(request.field, (DiagnosticRawValue.finite(value),))
    return observe_combined(request, values) if combined else observe_engine(request, values)


def _count(request: DiagnosticFormulaRequest, value: int) -> DiagnosticFormulaEvaluation:
    return observe_engine(
        request,
        DiagnosticRawNumbers.bind(request.field, (DiagnosticRawValue.unsigned(value),)),
    )


def _require_signal_shape(
    request: DiagnosticFormulaRequest,
    signal: DiagnosticLayerSignal,
    matrix: DiagnosticNumericMatrix,
) -> None:
    model = request.configuration.model_configuration
    layer = request.subject_id.primary_ordinal
    columns = (
        model.output_width
        if signal is DiagnosticLayerSignal.ACTIVATION_GRADIENT and layer == model.block_count
        else model.model_width
    )
    if (
        layer > model.block_count
        or matrix.row_count != require_workload(request.configuration).batch_size
    ):
        raise DiagnosticError("diagnostic layer signal shape disagrees with configuration")
    if matrix.column_count != columns:
        raise DiagnosticError("diagnostic layer signal shape disagrees with configuration")


def _signal_norm(
    request: DiagnosticFormulaRequest, signal: DiagnosticLayerSignal
) -> DiagnosticFormulaEvaluation:
    matrix = request.engine_snapshot.layer_signal(request.subject_id.primary_ordinal, signal)
    if matrix is None:
        reason = (
            DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE
            if signal is DiagnosticLayerSignal.ACTIVATION
            else DiagnosticUnavailableReasonCode.GRADIENT_SOURCE_UNAVAILABLE
        )
        return no_evidence(request, reason)
    _require_signal_shape(request, signal, matrix)
    return _single(request, reductions.root_mean_square(matrix.values))


def _belongs_to_layer(
    descriptor: ParameterDescriptor,
    layer: int,
    *,
    include_scale: bool,
    block_count: int,
) -> bool:
    if layer < block_count:
        return descriptor.block_ordinal == layer and (
            descriptor.kind == "matrix_weight"
            or (include_scale and descriptor.graph_role == "block_normalization_scale")
        )
    return layer == block_count and descriptor.graph_role in (
        "final_normalization_scale",
        "output_projection_weight",
    )


def _parameter_norm(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    layer = request.subject_id.primary_ordinal
    model = request.configuration.model_configuration
    square_sum = 0.0
    found = False
    for index, descriptor in enumerate(request.parameter_plan):
        if not _belongs_to_layer(
            descriptor, layer, include_scale=False, block_count=model.block_count
        ):
            continue
        found = True
        values = request.engine_snapshot.parameter(index)
        if values is None:
            return no_evidence(
                request, DiagnosticUnavailableReasonCode.PARAMETER_SOURCE_UNAVAILABLE
            )
        if len(values) != descriptor.shape.checked_element_count:
            raise DiagnosticError("diagnostic parameter evidence disagrees with its graph shape")
        square_sum += reductions.sum_of_squares(values, 0, len(values))
    if not found:
        raise DiagnosticError("diagnostic layer has no graph weights")
    return _single(request, math.sqrt(square_sum))


def _update_norm(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    layer = request.subject_id.primary_ordinal
    model = request.configuration.model_configuration
    square_sum = 0.0
    found = False
    for index, descriptor in enumerate(request.parameter_plan):
        if not _belongs_to_layer(
            descriptor, layer, include_scale=True, block_count=model.block_count
        ):
            continue
        found = True
        hypothesis = hypothetical_update(request, index)
        if hypothesis is None:
            return no_evidence(request, DiagnosticUnavailableReasonCode.UPDATE_SOURCE_UNAVAILABLE)
        square_sum += reductions.sum_of_squares(hypothesis.updates, 0, len(hypothesis.updates))
    if not found:
        raise DiagnosticError("diagnostic layer has no graph parameters")
    return _single(request, math.sqrt(square_sum), combined=True)


def _neuron_matrix(
    request: DiagnosticFormulaRequest, signal: DiagnosticNeuronSignal
) -> DiagnosticNumericMatrix | None:
    matrix = request.engine_snapshot.neuron_signal(request.subject_id.primary_ordinal, signal)
    if matrix is None:
        return None
    model = request.configuration.model_configuration
    if (
        matrix.row_count != require_workload(request.configuration).batch_size
        or matrix.column_count != model.intermediate_width
    ):
        raise DiagnosticError("diagnostic neuron signal shape disagrees with configuration")
    return matrix


def _dead_count(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    matrix = _neuron_matrix(request, DiagnosticNeuronSignal.ACTIVATION)
    if matrix is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE)
    count = sum(
        reductions.strict_absolute_fraction(
            reductions.column(matrix, neuron), reductions.ZERO_ABSOLUTE
        )
        > reductions.DEAD_ZERO_FRACTION
        for neuron in range(matrix.column_count)
    )
    return _count(request, count)


def _high_error_count(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    matrix = _neuron_matrix(request, DiagnosticNeuronSignal.ACTIVATION)
    if matrix is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE)
    losses = request.engine_snapshot.per_sample_losses()
    if losses is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.LOSS_SOURCE_UNAVAILABLE)
    if len(losses) != require_workload(request.configuration).batch_size:
        raise DiagnosticError("diagnostic per-sample loss shape disagrees with configuration")
    count = sum(
        reductions.error_correlation(reductions.column(matrix, neuron), losses)
        > reductions.HIGH_ERROR_CORRELATION
        for neuron in range(matrix.column_count)
    )
    return _count(request, count)


def _saturation_count(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    matrix = _neuron_matrix(request, DiagnosticNeuronSignal.GATE_PREACTIVATION)
    if matrix is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.GATE_SOURCE_UNAVAILABLE)
    count = 0
    for neuron in range(matrix.column_count):
        _open_rate, mean_sigmoid = reductions.gate_rates(reductions.column(matrix, neuron))
        count += int(mean_sigmoid > reductions.SATURATED_OPEN_MEAN)
        count += int(mean_sigmoid < reductions.SATURATED_CLOSED_MEAN)
    return _count(request, count)


def _neuron_count(
    request: DiagnosticFormulaRequest, kind: _NeuronCountKind
) -> DiagnosticFormulaEvaluation:
    model = request.configuration.model_configuration
    layer = request.subject_id.primary_ordinal
    if layer == model.block_count:
        return _count(request, 0)
    if not 0 <= layer < model.block_count:
        raise DiagnosticError("diagnostic layer ordinal is outside the graph roster")
    if kind is _NeuronCountKind.DEAD:
        return _dead_count(request)
    if kind is _NeuronCountKind.HIGH_ERROR:
        return _high_error_count(request)
    return _saturation_count(request)


def evaluate(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    """Evaluate one registered per-layer field."""

    suffix = request.field.field_id.removeprefix("diagnostics.raw.v1.per_layer.")
    if suffix == "activation_norm":
        return _signal_norm(request, DiagnosticLayerSignal.ACTIVATION)
    if suffix == "gradient_norm":
        return _signal_norm(request, DiagnosticLayerSignal.ACTIVATION_GRADIENT)
    if suffix == "weight_norm":
        return _parameter_norm(request)
    if suffix == "update_norm":
        return _update_norm(request)
    kinds = {
        "dead_neuron_count": _NeuronCountKind.DEAD,
        "high_error_neuron_count": _NeuronCountKind.HIGH_ERROR,
        "saturation_count": _NeuronCountKind.SATURATED,
    }
    try:
        return _neuron_count(request, kinds[suffix])
    except KeyError as error:
        raise DiagnosticError(
            "per-layer formula identity is outside the closed registry"
        ) from error
