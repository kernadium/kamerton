"""Closed per-neuron raw-v1 diagnostic formula evaluations."""

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    GraphParameterRole,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.diagnostics.core import (
    _Evaluation,
    _NEAR_ZERO_ABSOLUTE,
    _no_evidence,
    _ZERO_ABSOLUTE,
)
from kamerton_mojo.diagnostics.reductions import (
    _absolute_mean,
    _add64,
    _column,
    _distribution,
    _error_correlation,
    _gate_rates,
    _multiply64,
    _sqrt64,
    _strict_absolute_fraction,
)
from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticField,
    DiagnosticNeuronSignal,
    DiagnosticUnavailableReason,
)
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticNumericSeries,
    DiagnosticSubject,
)
from kamerton_mojo.diagnostics.snapshot_ports import (
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
)

from kamerton_mojo.diagnostics.formula_inputs import (
    _finite_values,
    _engine_observed,
    _required_workload,
    _require_neuron_matrix,
    _require_parameter,
)


def _optional_neuron_column[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    block_number: Int32,
    neuron_index: Int32,
    signal: DiagnosticNeuronSignal,
    engine: EngineSnapshot,
) raises DiagnosticError -> Optional[DiagnosticNumericSeries]:
    if not engine.has_neuron_signal(block_number, signal):
        return Optional[DiagnosticNumericSeries]()
    var matrix = _require_neuron_matrix(
        model,
        _required_workload(configuration),
        block_number,
        signal,
        engine,
    )
    return Optional(_column(matrix, UInt64(neuron_index)))


def _neuron_activation_statistics[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    block_number: Int32,
    neuron_index: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var values = _optional_neuron_column(
        configuration,
        model,
        block_number,
        neuron_index,
        DiagnosticNeuronSignal.activation,
        engine,
    )
    if not values:
        return _no_evidence(
            DiagnosticUnavailableReason.activation_source_unavailable
        )
    var distribution = _distribution(values.value())
    return _engine_observed(
        field,
        _finite_values(
            distribution[0],
            distribution[1],
            distribution[3],
            distribution[4],
        ),
        engine,
    )


def _neuron_gradient_statistics[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    block_number: Int32,
    neuron_index: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var values = _optional_neuron_column(
        configuration,
        model,
        block_number,
        neuron_index,
        DiagnosticNeuronSignal.gradient,
        engine,
    )
    if not values:
        return _no_evidence(
            DiagnosticUnavailableReason.gradient_source_unavailable
        )
    var distribution = _distribution(values.value())
    return _engine_observed(
        field,
        _finite_values(
            distribution[0], distribution[1], _sqrt64(distribution[2])
        ),
        engine,
    )


def _neuron_absolute_fraction[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    block_number: Int32,
    neuron_index: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var values = _optional_neuron_column(
        configuration,
        model,
        block_number,
        neuron_index,
        DiagnosticNeuronSignal.activation,
        engine,
    )
    if not values:
        return _no_evidence(
            DiagnosticUnavailableReason.activation_source_unavailable
        )
    var threshold = (
        _ZERO_ABSOLUTE if field
        == DiagnosticField.zero_fraction else _NEAR_ZERO_ABSOLUTE
    )
    return _engine_observed(
        field,
        _finite_values(_strict_absolute_fraction(values.value(), threshold)),
        engine,
    )


def _neuron_contribution[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    plan: ParameterShapePlan,
    model: ModelConfiguration,
    block_number: Int32,
    neuron_index: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var activation = _optional_neuron_column(
        configuration,
        model,
        block_number,
        neuron_index,
        DiagnosticNeuronSignal.activation,
        engine,
    )
    if not activation:
        return _no_evidence(
            DiagnosticUnavailableReason.activation_source_unavailable
        )
    var down_index = Int32(-1)
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
        except _:
            raise DiagnosticError.parameter_plan_mismatch
        if (
            descriptor.graph_role()
            == GraphParameterRole.block_down_projection_weight
            and descriptor.has_block_ordinal()
        ):
            var ordinal: Int32
            try:
                ordinal = descriptor.block_ordinal()
            except _:
                raise DiagnosticError.parameter_plan_mismatch
            if ordinal == block_number:
                down_index = Int32(parameter_index)
                break
    if down_index < 0:
        raise DiagnosticError.parameter_plan_mismatch
    if not engine.has_parameter(UInt64(down_index)):
        return _no_evidence(
            DiagnosticUnavailableReason.parameter_source_unavailable
        )
    var down_projection = _require_parameter(plan, down_index, engine)
    var output_rows = UInt64(model.model_width())
    var intermediate_width = UInt64(model.intermediate_width())
    var outgoing_square_sum = Float64(0)
    for output_row in range(Int(output_rows)):
        var weight = down_projection.value_at(
            UInt64(output_row) * intermediate_width + UInt64(neuron_index)
        )
        outgoing_square_sum = _add64(
            outgoing_square_sum, _multiply64(weight, weight)
        )
    var contribution = _multiply64(
        _absolute_mean(activation.value(), 0, activation.value().count()),
        _sqrt64(outgoing_square_sum),
    )
    return _engine_observed(field, _finite_values(contribution), engine)


def _neuron_error_correlation[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    block_number: Int32,
    neuron_index: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not engine.has_neuron_signal(
        block_number, DiagnosticNeuronSignal.activation
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.activation_source_unavailable
        )
    if not engine.has_per_sample_losses():
        return _no_evidence(DiagnosticUnavailableReason.loss_source_unavailable)
    var activation_matrix = _require_neuron_matrix(
        model,
        _required_workload(configuration),
        block_number,
        DiagnosticNeuronSignal.activation,
        engine,
    )
    var activation = _column(activation_matrix, UInt64(neuron_index))
    var losses = engine.per_sample_losses()
    if losses.count() != UInt64(_required_workload(configuration).batch_size()):
        raise DiagnosticError.invalid_snapshot_shape
    return _engine_observed(
        field,
        _finite_values(_error_correlation(activation, losses)),
        engine,
    )


def _neuron_gate_rates[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    configuration: ConfigurationRecord,
    model: ModelConfiguration,
    block_number: Int32,
    neuron_index: Int32,
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    var gate = _optional_neuron_column(
        configuration,
        model,
        block_number,
        neuron_index,
        DiagnosticNeuronSignal.gate_preactivation,
        engine,
    )
    if not gate:
        return _no_evidence(DiagnosticUnavailableReason.gate_source_unavailable)
    var rates = _gate_rates(gate.value())
    return _engine_observed(field, _finite_values(rates[0], rates[1]), engine)


def _neuron_evaluation[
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
    _ = snapshot_identity_sha256
    _ = optimizer.is_present()
    var model = configuration.model_configuration()
    var block_number = subject.primary_ordinal()
    var neuron_index = subject.member_ordinal()
    if field == DiagnosticField.activation_statistics:
        return _neuron_activation_statistics(
            configuration,
            model,
            block_number,
            neuron_index,
            field,
            engine,
        )
    if field == DiagnosticField.gradient_statistics:
        return _neuron_gradient_statistics(
            configuration,
            model,
            block_number,
            neuron_index,
            field,
            engine,
        )
    if (
        field == DiagnosticField.zero_fraction
        or field == DiagnosticField.near_zero_fraction
    ):
        return _neuron_absolute_fraction(
            configuration,
            model,
            block_number,
            neuron_index,
            field,
            engine,
        )
    if field == DiagnosticField.contribution_score:
        return _neuron_contribution(
            configuration,
            plan,
            model,
            block_number,
            neuron_index,
            field,
            engine,
        )
    if field == DiagnosticField.error_correlation_score:
        return _neuron_error_correlation(
            configuration,
            model,
            block_number,
            neuron_index,
            field,
            engine,
        )
    if field == DiagnosticField.gate_open_rate:
        return _neuron_gate_rates(
            configuration,
            model,
            block_number,
            neuron_index,
            field,
            engine,
        )
    raise DiagnosticError.invalid_formula_result
