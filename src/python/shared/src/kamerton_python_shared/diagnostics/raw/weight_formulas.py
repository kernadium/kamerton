"""Per-weight-block formulas and hypothetical AdamW update diagnostics."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from . import reductions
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
    observe_optimizer,
)
from .registry import weight_block_range
from .snapshots import (
    DiagnosticFormulaRequest,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
)

_Q8_CODE_COUNT = 256


@dataclass(frozen=True, slots=True)
class HypotheticalUpdate:
    updates: DiagnosticNumericSeries
    next_first_moments: DiagnosticNumericSeries


def _require_extent(
    request: DiagnosticFormulaRequest,
    parameter_index: int,
    values: DiagnosticNumericSeries,
) -> None:
    if len(values) != request.parameter_plan[parameter_index].shape.checked_element_count:
        raise DiagnosticError("diagnostic parameter evidence disagrees with its graph shape")


def _optimizer_state(
    request: DiagnosticFormulaRequest, parameter_index: int
) -> DiagnosticOptimizerParameterSnapshot | None:
    if request.optimizer_snapshot is None:
        return None
    state = request.optimizer_snapshot.parameter_state(parameter_index)
    if state is None:
        return None
    for values in (
        state.first_moment,
        state.second_moment,
        state.first_beta_product,
        state.second_beta_product,
    ):
        _require_extent(request, parameter_index, values)
    return state


def hypothetical_update(
    request: DiagnosticFormulaRequest, parameter_index: int
) -> HypotheticalUpdate | None:
    optimizer = request.configuration.optimizer_configuration
    gradient = request.engine_snapshot.parameter_gradient(parameter_index)
    state = _optimizer_state(request, parameter_index)
    if optimizer is None or gradient is None or state is None:
        return None
    _require_extent(request, parameter_index, gradient)
    updates: list[float] = []
    next_first_moments: list[float] = []
    for index, gradient_value in enumerate(gradient.values):
        next_first = (
            optimizer.beta_one * state.first_moment[index]
            + (1.0 - optimizer.beta_one) * gradient_value
        )
        next_second = (
            optimizer.beta_two * state.second_moment[index]
            + (1.0 - optimizer.beta_two) * gradient_value * gradient_value
        )
        first_correction = 1.0 - state.first_beta_product[index] * optimizer.beta_one
        second_correction = 1.0 - state.second_beta_product[index] * optimizer.beta_two
        if first_correction <= 0.0 or second_correction <= 0.0 or next_second < 0.0:
            raise DiagnosticError("diagnostic AdamW inputs cannot form a t+1 bias correction")
        next_first_moments.append(next_first)
        updates.append(
            optimizer.learning_rate
            * (next_first / first_correction)
            / (math.sqrt(next_second / second_correction) + optimizer.optimizer_epsilon)
        )
    return HypotheticalUpdate(
        DiagnosticNumericSeries(tuple(updates)),
        DiagnosticNumericSeries(tuple(next_first_moments)),
    )


def _block_range(request: DiagnosticFormulaRequest) -> tuple[int, int]:
    member = request.subject_id.member_ordinal
    if member is None:
        raise DiagnosticError("weight-block subject has no block coordinate")
    return weight_block_range(request.parameter_plan[request.subject_id.primary_ordinal], member)


def _parameter_block(
    request: DiagnosticFormulaRequest,
) -> (
    tuple[DiagnosticNumericSeries, DiagnosticNumericSeries, int, int]
    | DiagnosticUnavailableReasonCode
):
    index = request.subject_id.primary_ordinal
    start, count = _block_range(request)
    parameter = request.engine_snapshot.parameter(index)
    if parameter is None:
        return DiagnosticUnavailableReasonCode.PARAMETER_SOURCE_UNAVAILABLE
    _require_extent(request, index, parameter)
    gradient = request.engine_snapshot.parameter_gradient(index)
    if gradient is None:
        return DiagnosticUnavailableReasonCode.GRADIENT_SOURCE_UNAVAILABLE
    _require_extent(request, index, gradient)
    return parameter, gradient, start, count


def _absolute(request: DiagnosticFormulaRequest, maximum: bool) -> DiagnosticFormulaEvaluation:
    block = _parameter_block(request)
    if isinstance(block, DiagnosticUnavailableReasonCode):
        return no_evidence(request, block)
    parameter, gradient, start, count = block
    reducer = reductions.absolute_maximum if maximum else reductions.absolute_mean
    return observe_engine(
        request,
        DiagnosticRawNumbers.bind(
            request.field,
            (
                DiagnosticRawValue.finite(reducer(parameter, start, count)),
                DiagnosticRawValue.finite(reducer(gradient, start, count)),
            ),
        ),
    )


def _update_ratio(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    index = request.subject_id.primary_ordinal
    parameter = request.engine_snapshot.parameter(index)
    if parameter is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.PARAMETER_SOURCE_UNAVAILABLE)
    _require_extent(request, index, parameter)
    hypothesis = hypothetical_update(request, index)
    if hypothesis is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.UPDATE_SOURCE_UNAVAILABLE)
    start, count = _block_range(request)
    weight_mean = reductions.absolute_mean(parameter, start, count)
    update_mean = reductions.absolute_mean(hypothesis.updates, start, count)
    return observe_combined(
        request,
        DiagnosticRawNumbers.bind(
            request.field,
            (
                DiagnosticRawValue.finite(update_mean),
                DiagnosticRawValue.finite(
                    update_mean / (weight_mean + reductions.WEIGHT_RATIO_EPSILON)
                ),
            ),
        ),
    )


def _moment_norms(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    state = _optimizer_state(request, request.subject_id.primary_ordinal)
    if state is None:
        return no_evidence(
            request, DiagnosticUnavailableReasonCode.OPTIMIZER_MOMENT_SOURCE_UNAVAILABLE
        )
    start, count = _block_range(request)
    return observe_optimizer(
        request,
        DiagnosticRawNumbers.bind(
            request.field,
            (
                DiagnosticRawValue.finite(reductions.l2_norm(state.first_moment, start, count)),
                DiagnosticRawValue.finite(reductions.l2_norm(state.second_moment, start, count)),
            ),
        ),
    )


def _to_binary32(value: float) -> float:
    try:
        result = float(struct.unpack("<f", struct.pack("<f", value))[0])
    except OverflowError as error:
        raise DiagnosticError("diagnostic q8 candidate is not finite binary32") from error
    if not math.isfinite(result):
        raise DiagnosticError("diagnostic q8 candidate is not finite binary32")
    return result


def _nearest_code(normalized: float, codebook: DiagnosticNumericSeries) -> int:
    nearest = 0
    nearest_distance = abs(codebook[0] - normalized)
    for code in range(1, len(codebook)):
        distance = abs(codebook[code] - normalized)
        if distance < nearest_distance:
            nearest = code
            nearest_distance = distance
    return nearest


def _round_trip_error(
    values: DiagnosticNumericSeries,
    start: int,
    count: int,
    codebook: DiagnosticNumericSeries,
) -> float:
    logical = tuple(_to_binary32(values[start + offset]) for offset in range(count))
    scale = 0.0
    for value in logical:
        scale = max(scale, abs(value))
    if scale == 0.0:
        return 0.0
    error_sum = 0.0
    for value in logical:
        normalized = _to_binary32(value / scale)
        code = _nearest_code(normalized, codebook)
        round_trip = _to_binary32(scale * _to_binary32(codebook[code]))
        error_sum += abs(round_trip - value)
    return error_sum / count / (scale + reductions.WEIGHT_RATIO_EPSILON)


def _quantization_error(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    state = _optimizer_state(request, request.subject_id.primary_ordinal)
    optimizer = request.optimizer_snapshot
    if state is None or not state.uses_blockwise_q8 or optimizer is None:
        return no_evidence(request, DiagnosticUnavailableReasonCode.QUANTIZATION_SOURCE_UNAVAILABLE)
    codebook = optimizer.first_moment_codebook()
    hypothesis = hypothetical_update(request, request.subject_id.primary_ordinal)
    if codebook is None or len(codebook) != _Q8_CODE_COUNT or hypothesis is None:
        if codebook is not None and len(codebook) != _Q8_CODE_COUNT:
            raise DiagnosticError("diagnostic q8 codebook must contain 256 values")
        return no_evidence(request, DiagnosticUnavailableReasonCode.QUANTIZATION_SOURCE_UNAVAILABLE)
    start, count = _block_range(request)
    value = _round_trip_error(hypothesis.next_first_moments, start, count, codebook)
    return observe_combined(
        request,
        DiagnosticRawNumbers.bind(request.field, (DiagnosticRawValue.finite(value),)),
    )


def evaluate(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    """Evaluate one registered per-weight-block field."""

    suffix = request.field.field_id.removeprefix("diagnostics.raw.v1.per_weight_block.")
    if suffix == "absolute_mean":
        return _absolute(request, False)
    if suffix == "absolute_max":
        return _absolute(request, True)
    if suffix == "update_to_weight_ratio":
        return _update_ratio(request)
    if suffix == "moment_norms":
        return _moment_norms(request)
    if suffix == "quantization_error":
        return _quantization_error(request)
    raise DiagnosticError("per-weight-block formula identity is outside the closed registry")
