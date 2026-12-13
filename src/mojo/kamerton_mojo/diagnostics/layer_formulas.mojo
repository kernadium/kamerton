"""Closed per-layer raw-v1 diagnostic counts and norms."""

from std.collections import (
    List,
)

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    GraphParameterRole,
    ModelConfiguration,
    ParameterKind,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.diagnostics.core import (
    _DEAD_ZERO_FRACTION,
    _Evaluation,
    _HIGH_ERROR_CORRELATION,
    _no_evidence,
    _SATURATED_CLOSED_MEAN,
    _SATURATED_OPEN_MEAN,
    _ZERO_ABSOLUTE,
)
from kamerton_mojo.diagnostics.reductions import (
    _add64,
    _column,
    _error_correlation,
    _gate_rates,
    _root_mean_square,
    _sqrt64,
    _strict_absolute_fraction,
    _sum_of_squares,
)
from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticField,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
    DiagnosticUnavailableReason,
)
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticSubject,
)
from kamerton_mojo.diagnostics.snapshot_ports import (
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
)
from kamerton_mojo.diagnostics.metric_values import (
    DiagnosticRawValue,
)

from kamerton_mojo.diagnostics.formula_inputs import (
    _finite_values,
    _engine_observed,
    _combined_observed,
    _required_workload,
    _require_neuron_matrix,
    _require_layer_matrix,
    _require_parameter,
    _has_update_inputs,
    _update_hypothesis,
)


def _belongs_to_layer(
    descriptor: ParameterShapeDescriptor,
    layer_ordinal: Int32,
    include_scale: Bool,
    block_count: Int32,
) raises DiagnosticError -> Bool:
    if layer_ordinal < block_count:
        if not descriptor.has_block_ordinal():
            return False
        var ordinal: Int32
        try:
            ordinal = descriptor.block_ordinal()
        except _:
            raise DiagnosticError.parameter_plan_mismatch
        return ordinal == layer_ordinal and (
            descriptor.kind() == ParameterKind.matrix_weight
            or (
                include_scale
                and descriptor.graph_role()
                == GraphParameterRole.block_normalization_scale
            )
        )
    return layer_ordinal == block_count and (
        descriptor.graph_role() == GraphParameterRole.final_normalization_scale
        or descriptor.graph_role()
        == GraphParameterRole.output_projection_weight
    )


def _count_values(value: UInt64) -> List[DiagnosticRawValue]:
    return [DiagnosticRawValue.unsigned(value)]


def _layer_dead_neuron_count[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    layer_ordinal: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not engine.has_neuron_signal(
        layer_ordinal, DiagnosticNeuronSignal.activation
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.activation_source_unavailable
        )
    var matrix = _require_neuron_matrix(
        model,
        _required_workload(configuration),
        layer_ordinal,
        DiagnosticNeuronSignal.activation,
        engine,
    )
    var count = UInt64(0)
    for neuron_index in range(Int(matrix.column_count())):
        var values = _column(matrix, UInt64(neuron_index))
        if (
            _strict_absolute_fraction(values, _ZERO_ABSOLUTE)
            > _DEAD_ZERO_FRACTION
        ):
            count += 1
    return _engine_observed(field, _count_values(count), engine)


def _layer_high_error_neuron_count[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    layer_ordinal: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not engine.has_neuron_signal(
        layer_ordinal, DiagnosticNeuronSignal.activation
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.activation_source_unavailable
        )
    if not engine.has_per_sample_losses():
        return _no_evidence(DiagnosticUnavailableReason.loss_source_unavailable)
    var matrix = _require_neuron_matrix(
        model,
        _required_workload(configuration),
        layer_ordinal,
        DiagnosticNeuronSignal.activation,
        engine,
    )
    var losses = engine.per_sample_losses()
    if losses.count() != UInt64(_required_workload(configuration).batch_size()):
        raise DiagnosticError.invalid_snapshot_shape
    var count = UInt64(0)
    for neuron_index in range(Int(matrix.column_count())):
        var values = _column(matrix, UInt64(neuron_index))
        if _error_correlation(values, losses) > _HIGH_ERROR_CORRELATION:
            count += 1
    return _engine_observed(field, _count_values(count), engine)


def _layer_saturation_count[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    layer_ordinal: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not engine.has_neuron_signal(
        layer_ordinal, DiagnosticNeuronSignal.gate_preactivation
    ):
        return _no_evidence(DiagnosticUnavailableReason.gate_source_unavailable)
    var matrix = _require_neuron_matrix(
        model,
        _required_workload(configuration),
        layer_ordinal,
        DiagnosticNeuronSignal.gate_preactivation,
        engine,
    )
    var count = UInt64(0)
    for neuron_index in range(Int(matrix.column_count())):
        var values = _column(matrix, UInt64(neuron_index))
        var rates = _gate_rates(values)
        if rates[1] > _SATURATED_OPEN_MEAN:
            count += 1
        if rates[1] < _SATURATED_CLOSED_MEAN:
            count += 1
    return _engine_observed(field, _count_values(count), engine)


def _layer_count_evaluation[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot
](
    configuration: ConfigurationRecord,
    subject: DiagnosticSubject,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var model = configuration.model_configuration()
    var layer_ordinal = subject.primary_ordinal()
    if layer_ordinal == model.block_count():
        return _engine_observed(field, _count_values(0), engine)
    if layer_ordinal < 0 or layer_ordinal >= model.block_count():
        raise DiagnosticError.parameter_plan_mismatch
    if field == DiagnosticField.dead_neuron_count:
        return _layer_dead_neuron_count(
            configuration,
            model,
            layer_ordinal,
            field,
            engine,
        )
    if field == DiagnosticField.high_error_neuron_count:
        return _layer_high_error_neuron_count(
            configuration,
            model,
            layer_ordinal,
            field,
            engine,
        )
    if field == DiagnosticField.saturation_count:
        return _layer_saturation_count(
            configuration,
            model,
            layer_ordinal,
            field,
            engine,
        )
    raise DiagnosticError.invalid_formula_result


def _layer_activation_or_gradient_norm[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    layer_ordinal: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var signal = DiagnosticLayerSignal.activation
    var reason = DiagnosticUnavailableReason.activation_source_unavailable
    if field == DiagnosticField.gradient_norm:
        signal = DiagnosticLayerSignal.activation_gradient
        reason = DiagnosticUnavailableReason.gradient_source_unavailable
    if not engine.has_layer_signal(layer_ordinal, signal):
        return _no_evidence(reason)
    var workload = _required_workload(configuration)
    var matrix = _require_layer_matrix(
        model, workload, layer_ordinal, signal, engine
    )
    var values = matrix.values()
    return _engine_observed(
        field, _finite_values(_root_mean_square(values)), engine
    )


def _layer_weight_norm[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    plan: ParameterShapePlan,
    model: ModelConfiguration,
    layer_ordinal: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var square_sum = Float64(0)
    var found = False
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
        except _:
            raise DiagnosticError.parameter_plan_mismatch
        if not _belongs_to_layer(
            descriptor, layer_ordinal, False, model.block_count()
        ):
            continue
        found = True
        if not engine.has_parameter(UInt64(parameter_index)):
            return _no_evidence(
                DiagnosticUnavailableReason.parameter_source_unavailable
            )
        var parameter = _require_parameter(plan, Int32(parameter_index), engine)
        square_sum = _add64(
            square_sum,
            _sum_of_squares(parameter, 0, parameter.count()),
        )
    if not found:
        raise DiagnosticError.parameter_plan_mismatch
    return _engine_observed(field, _finite_values(_sqrt64(square_sum)), engine)


def _layer_update_norm[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    plan: ParameterShapePlan,
    model: ModelConfiguration,
    layer_ordinal: Int32,
    field: DiagnosticField,
    snapshot_identity_sha256: String,
    engine: EngineSnapshot,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> _Evaluation:
    var square_sum = Float64(0)
    var found = False
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
        except _:
            raise DiagnosticError.parameter_plan_mismatch
        if not _belongs_to_layer(
            descriptor, layer_ordinal, True, model.block_count()
        ):
            continue
        found = True
        if not _has_update_inputs(
            configuration, Int32(parameter_index), engine, optimizer
        ):
            return _no_evidence(
                DiagnosticUnavailableReason.update_source_unavailable
            )
        var hypothesis = _update_hypothesis(
            configuration,
            plan,
            Int32(parameter_index),
            engine,
            optimizer,
        )
        square_sum = _add64(
            square_sum,
            _sum_of_squares(hypothesis.updates, 0, hypothesis.updates.count()),
        )
    if not found:
        raise DiagnosticError.parameter_plan_mismatch
    return _combined_observed(
        field,
        _finite_values(_sqrt64(square_sum)),
        snapshot_identity_sha256,
    )


def _layer_evaluation[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    plan: ParameterShapePlan,
    subject: DiagnosticSubject,
    field: DiagnosticField,
    snapshot_identity_sha256: String,
    engine: EngineSnapshot,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> _Evaluation:
    var model = configuration.model_configuration()
    var layer_ordinal = subject.primary_ordinal()
    if (
        field == DiagnosticField.activation_norm
        or field == DiagnosticField.gradient_norm
    ):
        return _layer_activation_or_gradient_norm(
            configuration,
            model,
            layer_ordinal,
            field,
            engine,
        )
    if field == DiagnosticField.weight_norm:
        return _layer_weight_norm(
            plan,
            model,
            layer_ordinal,
            field,
            engine,
        )
    if field == DiagnosticField.update_norm:
        return _layer_update_norm(
            configuration,
            plan,
            model,
            layer_ordinal,
            field,
            snapshot_identity_sha256,
            engine,
            optimizer,
        )
    return _layer_count_evaluation(configuration, subject, field, engine)
