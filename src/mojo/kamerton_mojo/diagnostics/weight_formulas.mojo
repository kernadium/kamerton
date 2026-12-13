"""Closed per-weight-block raw-v1 diagnostic formula evaluations."""

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ParameterShapePlan,
)
from kamerton_mojo.diagnostics.core import (
    _Evaluation,
    _no_evidence,
    _WEIGHT_RATIO_EPSILON,
    _weight_block_range,
)
from kamerton_mojo.diagnostics.reductions import (
    _absolute_maximum,
    _absolute_mean,
    _add64,
    _divide64,
    _l2_norm,
)
from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticField,
    DiagnosticUnavailableReason,
)
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticSubject,
)
from kamerton_mojo.diagnostics.snapshot_ports import (
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
)

from kamerton_mojo.diagnostics.formula_inputs import (
    _finite_values,
    _engine_observed,
    _optimizer_observed,
    _combined_observed,
    _require_parameter,
    _require_gradient,
    _require_optimizer_state,
    _has_update_inputs,
    _update_hypothesis,
    _normalized_round_trip_error,
)


def _weight_absolute_statistics[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
](
    plan: ParameterShapePlan,
    parameter_index: Int32,
    block_range: Tuple[UInt64, UInt64],
    field: DiagnosticField,
    engine: EngineSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not engine.has_parameter(UInt64(parameter_index)):
        return _no_evidence(
            DiagnosticUnavailableReason.parameter_source_unavailable
        )
    var parameter = _require_parameter(plan, parameter_index, engine)
    if not engine.has_parameter_gradient(UInt64(parameter_index)):
        return _no_evidence(
            DiagnosticUnavailableReason.gradient_source_unavailable
        )
    var gradient = _require_gradient(plan, parameter_index, engine)
    if field == DiagnosticField.absolute_mean:
        return _engine_observed(
            field,
            _finite_values(
                _absolute_mean(parameter, block_range[0], block_range[1]),
                _absolute_mean(gradient, block_range[0], block_range[1]),
            ),
            engine,
        )
    return _engine_observed(
        field,
        _finite_values(
            _absolute_maximum(parameter, block_range[0], block_range[1]),
            _absolute_maximum(gradient, block_range[0], block_range[1]),
        ),
        engine,
    )


def _weight_update_ratio[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    plan: ParameterShapePlan,
    parameter_index: Int32,
    block_range: Tuple[UInt64, UInt64],
    field: DiagnosticField,
    snapshot_identity_sha256: String,
    engine: EngineSnapshot,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not engine.has_parameter(UInt64(parameter_index)):
        return _no_evidence(
            DiagnosticUnavailableReason.parameter_source_unavailable
        )
    var parameter = _require_parameter(plan, parameter_index, engine)
    if not _has_update_inputs(
        configuration, parameter_index, engine, optimizer
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.update_source_unavailable
        )
    var hypothesis = _update_hypothesis(
        configuration, plan, parameter_index, engine, optimizer
    )
    var weight_mean = _absolute_mean(parameter, block_range[0], block_range[1])
    var update_mean = _absolute_mean(
        hypothesis.updates, block_range[0], block_range[1]
    )
    var ratio = _divide64(
        update_mean, _add64(weight_mean, _WEIGHT_RATIO_EPSILON)
    )
    return _combined_observed(
        field,
        _finite_values(update_mean, ratio),
        snapshot_identity_sha256,
    )


def _weight_moment_norms[
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    plan: ParameterShapePlan,
    parameter_index: Int32,
    block_range: Tuple[UInt64, UInt64],
    field: DiagnosticField,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not optimizer.is_present() or not optimizer.has_parameter_state(
        UInt64(parameter_index)
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.optimizer_moment_source_unavailable
        )
    var state = _require_optimizer_state(plan, parameter_index, optimizer)
    var first = state.first_moment()
    var second = state.second_moment()
    return _optimizer_observed(
        field,
        _finite_values(
            _l2_norm(first, block_range[0], block_range[1]),
            _l2_norm(second, block_range[0], block_range[1]),
        ),
        optimizer,
    )


def _weight_quantization_error[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    plan: ParameterShapePlan,
    parameter_index: Int32,
    block_range: Tuple[UInt64, UInt64],
    field: DiagnosticField,
    snapshot_identity_sha256: String,
    engine: EngineSnapshot,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> _Evaluation:
    if not optimizer.is_present() or not optimizer.has_parameter_state(
        UInt64(parameter_index)
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.quantization_source_unavailable
        )
    var state = _require_optimizer_state(plan, parameter_index, optimizer)
    if (
        not state.uses_blockwise_q8()
        or not optimizer.has_first_moment_codebook()
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.quantization_source_unavailable
        )
    var codebook = optimizer.first_moment_codebook()
    if codebook.count() != 256:
        raise DiagnosticError.invalid_snapshot_shape
    if not _has_update_inputs(
        configuration, parameter_index, engine, optimizer
    ):
        return _no_evidence(
            DiagnosticUnavailableReason.quantization_source_unavailable
        )
    var hypothesis = _update_hypothesis(
        configuration, plan, parameter_index, engine, optimizer
    )
    return _combined_observed(
        field,
        _finite_values(
            _normalized_round_trip_error(
                hypothesis.next_first_moments,
                block_range[0],
                block_range[1],
                codebook,
            )
        ),
        snapshot_identity_sha256,
    )


def _weight_evaluation[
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
    var parameter_index = subject.primary_ordinal()
    var block_range = _weight_block_range(plan, subject)
    if (
        field == DiagnosticField.absolute_mean
        or field == DiagnosticField.absolute_max
    ):
        return _weight_absolute_statistics(
            plan,
            parameter_index,
            block_range,
            field,
            engine,
        )
    if field == DiagnosticField.update_to_weight_ratio:
        return _weight_update_ratio(
            configuration,
            plan,
            parameter_index,
            block_range,
            field,
            snapshot_identity_sha256,
            engine,
            optimizer,
        )
    if field == DiagnosticField.moment_norms:
        return _weight_moment_norms(
            plan,
            parameter_index,
            block_range,
            field,
            optimizer,
        )
    if field == DiagnosticField.quantization_error:
        return _weight_quantization_error(
            configuration,
            plan,
            parameter_index,
            block_range,
            field,
            snapshot_identity_sha256,
            engine,
            optimizer,
        )
    raise DiagnosticError.invalid_formula_result
