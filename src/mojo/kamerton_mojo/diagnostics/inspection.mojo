"""Public deterministic authenticated `diagnostics.inspect` operation."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.diagnostics.core import (
    _Evaluation,
    _evaluation_identity,
    _inspection_identity,
    _snapshot_identity,
    _subject_registry,
)
from kamerton_mojo.diagnostics.errors import DiagnosticError
from kamerton_mojo.diagnostics.formulas import _evaluate_formula
from kamerton_mojo.diagnostics.types import (
    DiagnosticEvidenceDisposition,
    DiagnosticField,
    DiagnosticProvenanceClass,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.diagnostics.metric_values import (
    DiagnosticInspection,
    DiagnosticMetric,
)
from kamerton_mojo.diagnostics.snapshot_ports import (
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
)


def _authenticate_snapshots[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    configuration_sha256: String,
    engine: EngineSnapshot,
    optimizer: OptimizerSnapshot,
) raises DiagnosticError -> Tuple[String, String]:
    if not _is_lowercase_sha256(configuration_sha256):
        raise DiagnosticError.invalid_identity
    var engine_identity = engine.snapshot_identity_sha256()
    if not _is_lowercase_sha256(engine_identity):
        raise DiagnosticError.invalid_identity
    if engine.configuration_sha256() != configuration_sha256:
        raise DiagnosticError.snapshot_mismatch

    var optimizer_identity = String()
    if optimizer.is_present():
        if not configuration.has_optimizer_configuration():
            raise DiagnosticError.snapshot_mismatch
        optimizer_identity = optimizer.snapshot_identity_sha256()
        if not _is_lowercase_sha256(optimizer_identity):
            raise DiagnosticError.invalid_identity
        var optimizer_variant: String
        try:
            optimizer_variant = (
                configuration.optimizer_configuration()
                .optimizer_variant()
                .identifier()
            )
        except _:
            raise DiagnosticError.snapshot_mismatch
        if (
            optimizer.configuration_sha256() != configuration_sha256
            or optimizer.parameter_generation_id()
            != engine.parameter_generation_id()
            or optimizer.optimizer_variant_id() != optimizer_variant
        ):
            raise DiagnosticError.snapshot_mismatch
    return (engine_identity, optimizer_identity)


def _require_evaluation_provenance(
    field: DiagnosticField,
    evaluation: _Evaluation,
    identities: Tuple[String, String],
    snapshot_identity: String,
) raises DiagnosticError:
    if evaluation.disposition == DiagnosticEvidenceDisposition.observed:
        var expected_provenance = field.provenance_class()
        if (
            (
                expected_provenance == DiagnosticProvenanceClass.engine_snapshot
                and evaluation.provenance_identity_sha256 != identities[0]
            )
            or (
                expected_provenance
                == DiagnosticProvenanceClass.optimizer_snapshot
                and evaluation.provenance_identity_sha256 != identities[1]
            )
            or (
                expected_provenance
                == DiagnosticProvenanceClass.engine_and_optimizer_snapshots
                and evaluation.provenance_identity_sha256 != snapshot_identity
            )
        ):
            raise DiagnosticError.invalid_formula_result


def inspect[
    EngineSnapshot: ReadOnlyDiagnosticEngineSnapshot,
    OptimizerSnapshot: ReadOnlyDiagnosticOptimizerSnapshot,
](
    configuration: ConfigurationRecord,
    configuration_sha256: String,
    engine_snapshot: EngineSnapshot,
    optimizer_snapshot: OptimizerSnapshot,
) raises DiagnosticError -> DiagnosticInspection:
    """Evaluate every required raw-v1 cell from one authenticated snapshot."""

    var identities = _authenticate_snapshots(
        configuration,
        configuration_sha256,
        engine_snapshot,
        optimizer_snapshot,
    )
    var snapshot_identity = _snapshot_identity(
        configuration_sha256,
        identities[0],
        identities[1],
        optimizer_snapshot.is_present(),
    )
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(configuration.model_configuration())
    except _:
        raise DiagnosticError.parameter_plan_mismatch
    var subjects = _subject_registry(configuration.model_configuration(), plan)
    var metrics = List[DiagnosticMetric]()
    for subject in subjects:
        for field_index in range(19):
            var field = DiagnosticField.from_index(field_index)
            if field.level() != subject.level():
                continue
            var evaluation = _evaluate_formula(
                configuration,
                plan,
                subject,
                field,
                snapshot_identity,
                engine_snapshot,
                optimizer_snapshot,
            )
            _require_evaluation_provenance(
                field, evaluation, identities, snapshot_identity
            )
            var evaluation_identity = _evaluation_identity(
                configuration_sha256,
                snapshot_identity,
                subject,
                field,
                evaluation,
            )
            var values = evaluation.values_copy()
            metrics.append(
                DiagnosticMetric(
                    subject,
                    field,
                    evaluation.disposition,
                    values,
                    evaluation.provenance_identity_sha256,
                    evaluation.unavailable_reason,
                    evaluation_identity,
                )
            )
    var inspection_identity = _inspection_identity(
        configuration_sha256, snapshot_identity, metrics
    )
    return DiagnosticInspection(
        configuration_sha256,
        snapshot_identity,
        inspection_identity,
        metrics^,
    )
