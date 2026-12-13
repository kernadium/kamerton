"""Per-neuron diagnostic formulas over captured immutable evidence."""

from __future__ import annotations

import math
from collections.abc import Callable

from . import reductions
from .configuration_auth import require_workload
from .contracts import (
    DiagnosticRawNumbers,
    DiagnosticRawValue,
    DiagnosticUnavailableReasonCode,
)
from .errors import DiagnosticError
from .evaluation import DiagnosticFormulaEvaluation, no_evidence, observe_engine
from .snapshots import DiagnosticFormulaRequest, DiagnosticNeuronSignal, DiagnosticNumericSeries


def _series(
    request: DiagnosticFormulaRequest,
    signal: DiagnosticNeuronSignal,
) -> DiagnosticNumericSeries | None:
    matrix = request.engine_snapshot.neuron_signal(request.subject_id.primary_ordinal, signal)
    if matrix is None:
        return None
    model = request.configuration.model_configuration
    if (
        matrix.row_count != require_workload(request.configuration).batch_size
        or matrix.column_count != model.intermediate_width
    ):
        raise DiagnosticError("diagnostic neuron signal shape disagrees with configuration")
    member = request.subject_id.member_ordinal
    if member is None:
        raise DiagnosticError("per-neuron subject has no member coordinate")
    return reductions.column(matrix, member)


def _reason(signal: DiagnosticNeuronSignal) -> DiagnosticUnavailableReasonCode:
    return {
        DiagnosticNeuronSignal.ACTIVATION: (
            DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE
        ),
        DiagnosticNeuronSignal.GRADIENT: (
            DiagnosticUnavailableReasonCode.GRADIENT_SOURCE_UNAVAILABLE
        ),
        DiagnosticNeuronSignal.GATE_PREACTIVATION: (
            DiagnosticUnavailableReasonCode.GATE_SOURCE_UNAVAILABLE
        ),
    }[signal]


def _statistics(
    request: DiagnosticFormulaRequest,
    signal: DiagnosticNeuronSignal,
) -> DiagnosticFormulaEvaluation:
    values = _series(request, signal)
    if values is None:
        return no_evidence(request, _reason(signal))
    statistics = (
        reductions.activation_statistics(request.field, values)
        if signal is DiagnosticNeuronSignal.ACTIVATION
        else reductions.gradient_statistics(request.field, values)
    )
    return observe_engine(request, statistics)


def _single(request: DiagnosticFormulaRequest, value: float) -> DiagnosticFormulaEvaluation:
    return observe_engine(
        request,
        DiagnosticRawNumbers.bind(request.field, (DiagnosticRawValue.finite(value),)),
    )


def _fraction(request: DiagnosticFormulaRequest, threshold: float) -> DiagnosticFormulaEvaluation:
    values = _series(request, DiagnosticNeuronSignal.ACTIVATION)
    return (
        no_evidence(request, DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE)
        if values is None
        else _single(request, reductions.strict_absolute_fraction(values, threshold))
    )


def _down_projection(request: DiagnosticFormulaRequest) -> DiagnosticNumericSeries | None:
    for parameter_index, descriptor in enumerate(request.parameter_plan):
        if (
            descriptor.graph_role != "block_down_projection_weight"
            or descriptor.block_ordinal != request.subject_id.primary_ordinal
        ):
            continue
        model = request.configuration.model_configuration
        if descriptor.shape.dimensions != (model.model_width, model.intermediate_width):
            raise DiagnosticError("diagnostic down-projection descriptor has an invalid shape")
        values = request.engine_snapshot.parameter(parameter_index)
        if values is not None and len(values) != descriptor.shape.checked_element_count:
            raise DiagnosticError("diagnostic down-projection evidence has an invalid extent")
        return values
    raise DiagnosticError("diagnostic block has no down-projection parameter")


def _contribution(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    activation = _series(request, DiagnosticNeuronSignal.ACTIVATION)
    if activation is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE)
    down_projection = _down_projection(request)
    if down_projection is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.PARAMETER_SOURCE_UNAVAILABLE)
    model = request.configuration.model_configuration
    neuron_index = request.subject_id.member_ordinal
    if neuron_index is None:
        raise DiagnosticError("per-neuron subject has no member coordinate")
    outgoing_square_sum = 0.0
    for output_row in range(len(down_projection) // model.intermediate_width):
        value = down_projection[output_row * model.intermediate_width + neuron_index]
        outgoing_square_sum += value * value
    return _single(request, reductions.mean_absolute(activation) * math.sqrt(outgoing_square_sum))


def _correlation(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    activation = _series(request, DiagnosticNeuronSignal.ACTIVATION)
    if activation is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE)
    losses = request.engine_snapshot.per_sample_losses()
    if losses is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.LOSS_SOURCE_UNAVAILABLE)
    if len(losses) != require_workload(request.configuration).batch_size:
        raise DiagnosticError("diagnostic per-sample loss shape disagrees with configuration")
    return _single(request, reductions.error_correlation(activation, losses))


def _gate_rates(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    gate = _series(request, DiagnosticNeuronSignal.GATE_PREACTIVATION)
    if gate is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.GATE_SOURCE_UNAVAILABLE)
    open_rate, mean_sigmoid = reductions.gate_rates(gate)
    return observe_engine(
        request,
        DiagnosticRawNumbers.bind(
            request.field,
            (DiagnosticRawValue.finite(open_rate), DiagnosticRawValue.finite(mean_sigmoid)),
        ),
    )


def _activation_statistics(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    return _statistics(request, DiagnosticNeuronSignal.ACTIVATION)


def _gradient_statistics(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    return _statistics(request, DiagnosticNeuronSignal.GRADIENT)


def _zero_fraction(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    return _fraction(request, reductions.ZERO_ABSOLUTE)


def _near_zero_fraction(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    return _fraction(request, reductions.NEAR_ZERO_ABSOLUTE)


_EVALUATORS: dict[str, Callable[[DiagnosticFormulaRequest], DiagnosticFormulaEvaluation]] = {
    "activation_statistics": _activation_statistics,
    "gradient_statistics": _gradient_statistics,
    "zero_fraction": _zero_fraction,
    "near_zero_fraction": _near_zero_fraction,
    "contribution_score": _contribution,
    "error_correlation_score": _correlation,
    "gate_open_rate": _gate_rates,
}


def evaluate(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    """Evaluate one registered per-neuron field."""

    suffix = request.field.field_id.removeprefix("diagnostics.raw.v1.per_neuron.")
    try:
        evaluator = _EVALUATORS[suffix]
    except KeyError as error:
        raise DiagnosticError(
            "per-neuron formula identity is outside the closed registry"
        ) from error
    return evaluator(request)
