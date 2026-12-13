"""Closed raw-v1 diagnostic formula dispatch over immutable snapshot ports."""

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ParameterShapePlan,
)
from kamerton_mojo.diagnostics.core import (
    _Evaluation,
)

from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticField,
)
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticSubject,
)
from kamerton_mojo.diagnostics.snapshot_ports import (
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
)

from kamerton_mojo.diagnostics.neuron_formulas import _neuron_evaluation
from kamerton_mojo.diagnostics.weight_formulas import _weight_evaluation
from kamerton_mojo.diagnostics.layer_formulas import _layer_evaluation


def _evaluate_formula[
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
    if subject.level() != field.level():
        raise DiagnosticError.invalid_formula_result
    if subject.level().identifier() == "per_neuron":
        return _neuron_evaluation(
            configuration,
            plan,
            subject,
            field,
            snapshot_identity_sha256,
            engine,
            optimizer,
        )
    if subject.level().identifier() == "per_weight_block":
        return _weight_evaluation(
            configuration,
            plan,
            subject,
            field,
            snapshot_identity_sha256,
            engine,
            optimizer,
        )
    return _layer_evaluation(
        configuration,
        plan,
        subject,
        field,
        snapshot_identity_sha256,
        engine,
        optimizer,
    )
