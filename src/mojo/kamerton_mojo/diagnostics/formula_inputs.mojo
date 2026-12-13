"""Immutable diagnostic snapshot admission and exact update hypotheses."""

from std.collections import (
    List,
)
from std.math import (
    abs,
    isfinite,
)

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    WorkloadConfiguration,
)
from kamerton_mojo.diagnostics.core import (
    _Evaluation,
    _observed,
    _parameter_extent,
    _WEIGHT_RATIO_EPSILON,
)
from kamerton_mojo.diagnostics.reductions import (
    _add64,
    _divide64,
    _multiply64,
    _sqrt64,
    _subtract64,
)
from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticField,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
)
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
)
from kamerton_mojo.diagnostics.snapshot_ports import (
    DiagnosticOptimizerParameterSnapshot,
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
)
from kamerton_mojo.diagnostics.metric_values import (
    DiagnosticRawValue,
)


@no_inline
def _divide32(numerator: Float32, denominator: Float32) -> Float32:
    return numerator / denominator


@no_inline
def _multiply32(left: Float32, right: Float32) -> Float32:
    return left * right


def _finite_values(
    first: Float64,
) raises DiagnosticError -> List[DiagnosticRawValue]:
    return [DiagnosticRawValue.finite(first)]


def _finite_values(
    first: Float64, second: Float64
) raises DiagnosticError -> List[DiagnosticRawValue]:
    return [
        DiagnosticRawValue.finite(first),
        DiagnosticRawValue.finite(second),
    ]


def _finite_values(
    first: Float64, second: Float64, third: Float64
) raises DiagnosticError -> List[DiagnosticRawValue]:
    return [
        DiagnosticRawValue.finite(first),
        DiagnosticRawValue.finite(second),
        DiagnosticRawValue.finite(third),
    ]


def _finite_values(
    first: Float64,
    second: Float64,
    third: Float64,
    fourth: Float64,
) raises DiagnosticError -> List[DiagnosticRawValue]:
    return [
        DiagnosticRawValue.finite(first),
        DiagnosticRawValue.finite(second),
        DiagnosticRawValue.finite(third),
        DiagnosticRawValue.finite(fourth),
    ]


def _engine_observed[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot
](
    field: DiagnosticField,
    values: List[DiagnosticRawValue],
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    return _observed(field, values, engine.snapshot_identity_sha256())


def _optimizer_observed[
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot
](
    field: DiagnosticField,
    values: List[DiagnosticRawValue],
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not optimizer.is_present():
        raise DiagnosticError.invalid_formula_result
    return _observed(field, values, optimizer.snapshot_identity_sha256())


def _combined_observed(
    field: DiagnosticField,
    values: List[DiagnosticRawValue],
    snapshot_identity_sha256: String,
) raises DiagnosticError -> _Evaluation:
    return _observed(field, values, snapshot_identity_sha256)


def _required_workload(
    configuration: ConfigurationRecord,
) raises DiagnosticError -> WorkloadConfiguration:
    if not configuration.has_workload_configuration():
        raise DiagnosticError.snapshot_mismatch
    try:
        return configuration.workload_configuration().copy()
    except _:
        raise DiagnosticError.snapshot_mismatch


def _require_neuron_matrix[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot
](
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    block_number: Int32,
    signal: DiagnosticNeuronSignal,
    engine: EngineSnapshot,
) raises DiagnosticError -> DiagnosticNumericMatrix:
    var matrix = engine.neuron_signal(block_number, signal)
    if matrix.row_count() != UInt64(
        workload.batch_size()
    ) or matrix.column_count() != UInt64(model.intermediate_width()):
        raise DiagnosticError.invalid_snapshot_shape
    return matrix^


def _require_layer_matrix[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot
](
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    layer_ordinal: Int32,
    signal: DiagnosticLayerSignal,
    engine: EngineSnapshot,
) raises DiagnosticError -> DiagnosticNumericMatrix:
    var matrix = engine.layer_signal(layer_ordinal, signal)
    var expected_columns = UInt64(model.model_width())
    if (
        signal == DiagnosticLayerSignal.activation_gradient
        and layer_ordinal == model.block_count()
    ):
        expected_columns = UInt64(model.output_width())
    if (
        layer_ordinal < 0
        or layer_ordinal > model.block_count()
        or matrix.row_count() != UInt64(workload.batch_size())
        or matrix.column_count() != expected_columns
    ):
        raise DiagnosticError.invalid_snapshot_shape
    return matrix^


def _require_parameter[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot
](
    plan: ParameterShapePlan, parameter_index: Int32, engine: EngineSnapshot
) raises DiagnosticError -> DiagnosticNumericSeries:
    var values = engine.parameter(UInt64(parameter_index))
    if values.count() != _parameter_extent(plan, parameter_index):
        raise DiagnosticError.invalid_snapshot_shape
    return values^


def _require_gradient[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot
](
    plan: ParameterShapePlan, parameter_index: Int32, engine: EngineSnapshot
) raises DiagnosticError -> DiagnosticNumericSeries:
    var values = engine.parameter_gradient(UInt64(parameter_index))
    if values.count() != _parameter_extent(plan, parameter_index):
        raise DiagnosticError.invalid_snapshot_shape
    return values^


def _require_optimizer_state[
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot
](
    plan: ParameterShapePlan,
    parameter_index: Int32,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> DiagnosticOptimizerParameterSnapshot:
    var state = optimizer.parameter_state(UInt64(parameter_index))
    var expected = _parameter_extent(plan, parameter_index)
    var first = state.first_moment()
    var second = state.second_moment()
    var first_product = state.first_beta_product()
    var second_product = state.second_beta_product()
    if (
        first.count() != expected
        or second.count() != expected
        or first_product.count() != expected
        or second_product.count() != expected
    ):
        raise DiagnosticError.invalid_snapshot_shape
    return state^


def _optimizer_configuration(
    configuration: ConfigurationRecord,
) raises DiagnosticError -> OptimizerConfiguration:
    try:
        return configuration.optimizer_configuration()
    except _:
        raise DiagnosticError.snapshot_mismatch


@fieldwise_init
struct _UpdateHypothesis(Movable):
    var updates: DiagnosticNumericSeries
    var next_first_moments: DiagnosticNumericSeries


def _has_update_inputs[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    parameter_index: Int32,
    engine: EngineSnapshot,
    optimizer: OptimizerSnapshot,
) -> Bool:
    return (
        configuration.has_optimizer_configuration()
        and optimizer.is_present()
        and engine.has_parameter_gradient(UInt64(parameter_index))
        and optimizer.has_parameter_state(UInt64(parameter_index))
    )


def _update_hypothesis[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    plan: ParameterShapePlan,
    parameter_index: Int32,
    engine: EngineSnapshot,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> _UpdateHypothesis:
    """Evaluate AdamW `t+1` raw moments, corrections, and pre-decay update."""

    if not _has_update_inputs(
        configuration, parameter_index, engine, optimizer
    ):
        raise DiagnosticError.snapshot_source_refused
    var optimizer_configuration = _optimizer_configuration(configuration)
    var gradient = _require_gradient(plan, parameter_index, engine)
    var state = _require_optimizer_state(plan, parameter_index, optimizer)
    var first = state.first_moment()
    var second = state.second_moment()
    var first_product = state.first_beta_product()
    var second_product = state.second_beta_product()
    var beta_one = Float64(optimizer_configuration.beta_one())
    var beta_two = Float64(optimizer_configuration.beta_two())
    var one_minus_beta_one = _subtract64(1.0, beta_one)
    var one_minus_beta_two = _subtract64(1.0, beta_two)
    var updates = List[Float64](capacity=Int(gradient.count()))
    var next_first_moments = List[Float64](capacity=Int(gradient.count()))
    for index in range(Int(gradient.count())):
        var logical_index = UInt64(index)
        var gradient_value = gradient.value_at(logical_index)
        var next_first = _add64(
            _multiply64(beta_one, first.value_at(logical_index)),
            _multiply64(one_minus_beta_one, gradient_value),
        )
        var gradient_square = _multiply64(gradient_value, gradient_value)
        var next_second = _add64(
            _multiply64(beta_two, second.value_at(logical_index)),
            _multiply64(one_minus_beta_two, gradient_square),
        )
        var next_first_product = _multiply64(
            first_product.value_at(logical_index), beta_one
        )
        var next_second_product = _multiply64(
            second_product.value_at(logical_index), beta_two
        )
        var first_correction = _subtract64(1.0, next_first_product)
        var second_correction = _subtract64(1.0, next_second_product)
        if (
            first_correction <= 0.0
            or second_correction <= 0.0
            or next_second < 0.0
        ):
            raise DiagnosticError.invalid_optimizer_state
        var corrected_first = _divide64(next_first, first_correction)
        var corrected_second = _divide64(next_second, second_correction)
        var denominator = _add64(
            _sqrt64(corrected_second),
            Float64(optimizer_configuration.optimizer_epsilon()),
        )
        var update = _divide64(
            _multiply64(
                Float64(optimizer_configuration.learning_rate()),
                corrected_first,
            ),
            denominator,
        )
        if not isfinite(next_first) or not isfinite(update):
            raise DiagnosticError.invalid_formula_result
        next_first_moments.append(next_first)
        updates.append(update)
    var update_series = DiagnosticNumericSeries(updates)
    var next_first_series = DiagnosticNumericSeries(next_first_moments)
    return _UpdateHypothesis(update_series^, next_first_series^)


def _normalized_round_trip_error(
    next_first: DiagnosticNumericSeries,
    start: UInt64,
    count: UInt64,
    codebook: DiagnosticNumericSeries,
) raises DiagnosticError -> Float64:
    """Return `mean(abs(q8_round_trip-logical))/(block_scale+1e-12)`."""

    if codebook.count() != 256:
        raise DiagnosticError.invalid_snapshot_shape
    var logical = List[Float32](capacity=Int(count))
    var scale = Float32(0)
    for offset in range(Int(count)):
        var value = Float32(next_first.value_at(start + UInt64(offset)))
        if not isfinite(value):
            raise DiagnosticError.invalid_formula_result
        logical.append(value)
        var magnitude = abs(value)
        if magnitude > scale:
            scale = magnitude
    if scale == 0.0:
        return 0.0
    var error_sum = Float64(0)
    for offset in range(Int(count)):
        var normalized = _divide32(logical[offset], scale)
        var nearest_code = UInt64(0)
        var nearest_distance = abs(codebook.value_at(0) - Float64(normalized))
        for code in range(1, 256):
            var distance = abs(
                codebook.value_at(UInt64(code)) - Float64(normalized)
            )
            if distance < nearest_distance:
                nearest_code = UInt64(code)
                nearest_distance = distance
        var code_value = Float32(codebook.value_at(nearest_code))
        var round_trip = _multiply32(scale, code_value)
        if not isfinite(code_value) or not isfinite(round_trip):
            raise DiagnosticError.invalid_formula_result
        error_sum = _add64(
            error_sum, abs(Float64(round_trip) - Float64(logical[offset]))
        )
    return _divide64(
        _divide64(error_sum, Float64(count)),
        _add64(Float64(scale), _WEIGHT_RATIO_EPSILON),
    )
