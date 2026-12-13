"""Shared Python-family raw diagnostic inspection over read-only snapshots."""

from __future__ import annotations

import hmac
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from kamerton_canonical.configuration import ConfigurationRecord

from . import layer_formulas, neuron_formulas, weight_formulas
from .configuration_auth import reauthenticate_configuration
from .contracts import (
    DiagnosticInspection,
    DiagnosticLevel,
    DiagnosticMetric,
    DiagnosticProvenance,
    DiagnosticProvenanceClass,
    require_sha256,
)
from .errors import DiagnosticError
from .evaluation import DiagnosticFormulaEvaluation
from .identities import evaluation_identity, inspection_identity, snapshot_identity
from .registry import DIAGNOSTIC_FIELD_REGISTRY_VERSION, create_subjects, fields_for
from .snapshots import DiagnosticFormulaRequest, DiagnosticInspectionRequest


def evaluate_registry_metrics[Subject, Field, Request, Evaluation, Metric](
    subjects: tuple[Subject, ...],
    fields_for_subject: Callable[[Subject], tuple[Field, ...]],
    bind_request: Callable[[Subject, Field], Request],
    evaluate: Callable[[Request], Evaluation],
    bind_metric: Callable[[Request, Evaluation], Metric],
) -> tuple[Metric, ...]:
    """The one ordered complete registry traversal; consumers retain authenticated DTO binding."""

    metrics: list[Metric] = []
    for subject in subjects:
        for field in fields_for_subject(subject):
            request = bind_request(subject, field)
            metrics.append(bind_metric(request, evaluate(request)))
    return tuple(metrics)


def authenticate_formula_result(
    claimed: str, expected: str, require_provenance: Callable[[], bool], digest_message: str
) -> None:
    """Require the authenticated digest before accessing the provenance binding."""

    if not hmac.compare_digest(claimed, expected):
        raise DiagnosticError(digest_message)
    if not require_provenance():
        raise DiagnosticError("diagnostic formula output failed provenance authentication")


class _MetricEvaluation[Disposition, Numbers, Provenance, Reason](Protocol):
    @property
    def disposition(self) -> Disposition: ...

    @property
    def raw_numbers(self) -> Numbers: ...

    @property
    def provenance(self) -> Provenance | None: ...

    @property
    def unavailable_reason(self) -> Reason | None: ...

    @property
    def evaluation_identity_sha256(self) -> str: ...


@dataclass(frozen=True, slots=True)
class FormulaMetricBindings[
    Subject,
    Field,
    Disposition,
    Numbers,
    Provenance: DiagnosticProvenance,
    Reason,
    Metric,
]:
    """Typed native identity, provenance and constructor bindings for one metric."""

    identity: Callable[[Disposition, Numbers, Provenance | None, Reason | None], str]
    provenance_class: DiagnosticProvenanceClass
    construct: Callable[
        [Subject, Field, Disposition, Numbers, Provenance | None, Reason | None, str], Metric
    ]
    digest_message: str


@dataclass(frozen=True, slots=True)
class InspectionPublication[Metric, Inspection]:
    """Publish the complete authenticated metric sequence using native identity/DTO bindings."""

    version: str
    configuration_sha256: str
    snapshot_sha256: str
    identity: Callable[[str, str, str, tuple[Metric, ...]], str]
    construct: Callable[[str, str, str, tuple[Metric, ...], str], Inspection]

    def publish(self, capture: Callable[[], tuple[Metric, ...]]) -> Inspection:
        captured = capture()
        identity = self.identity(
            self.version, self.configuration_sha256, self.snapshot_sha256, captured
        )
        return self.construct(
            self.version, self.configuration_sha256, self.snapshot_sha256, captured, identity
        )


def project_formula_metric[
    Subject,
    Field,
    Disposition,
    Numbers,
    Provenance: DiagnosticProvenance,
    Reason,
    Metric,
](
    coordinates: tuple[Subject, Field],
    evaluation: _MetricEvaluation[Disposition, Numbers, Provenance, Reason],
    bindings: FormulaMetricBindings[
        Subject, Field, Disposition, Numbers, Provenance, Reason, Metric
    ],
) -> Metric:
    """Authenticate one verdict and publish its unchanged fields through the native constructor."""

    subject, field = coordinates
    expected = bindings.identity(
        evaluation.disposition,
        evaluation.raw_numbers,
        evaluation.provenance,
        evaluation.unavailable_reason,
    )
    authenticate_formula_result(
        evaluation.evaluation_identity_sha256,
        expected,
        lambda: (
            evaluation.provenance is None
            or evaluation.provenance.provenance_class is bindings.provenance_class
        ),
        bindings.digest_message,
    )
    return bindings.construct(
        subject,
        field,
        evaluation.disposition,
        evaluation.raw_numbers,
        evaluation.provenance,
        evaluation.unavailable_reason,
        evaluation.evaluation_identity_sha256,
    )


def inspect(request: DiagnosticInspectionRequest) -> DiagnosticInspection:
    """Evaluate every raw registry cell without mutating either source snapshot."""

    if type(request) is not DiagnosticInspectionRequest:
        raise DiagnosticError("diagnostics.inspect requires an exact inspection request")
    configuration, configuration_sha256 = reauthenticate_configuration(
        request.configuration,
        "inspect",
    )
    combined_snapshot = _authenticate_snapshots(request, configuration, configuration_sha256)
    subjects, parameter_plan = create_subjects(configuration.model_configuration)
    captured = evaluate_registry_metrics(
        subjects,
        lambda subject: fields_for(subject.level),
        lambda subject, field: DiagnosticFormulaRequest(
            configuration,
            configuration_sha256,
            parameter_plan,
            combined_snapshot,
            request.engine_snapshot,
            request.optimizer_snapshot,
            subject,
            field,
        ),
        evaluate_formula,
        _metric,
    )
    return InspectionPublication(
        DIAGNOSTIC_FIELD_REGISTRY_VERSION,
        configuration_sha256,
        combined_snapshot,
        inspection_identity,
        DiagnosticInspection,
    ).publish(lambda: captured)


def _authenticate_snapshots(
    request: DiagnosticInspectionRequest,
    configuration: ConfigurationRecord,
    configuration_sha256: str,
) -> str:
    engine = request.engine_snapshot
    try:
        engine_snapshot = require_sha256(
            engine.snapshot_identity_sha256,
            "diagnostic engine snapshot",
        )
        require_sha256(engine.parameter_generation_id, "diagnostic parameter generation")
        if engine.configuration_sha256 != configuration_sha256:
            raise DiagnosticError("diagnostic engine snapshot belongs to another configuration")
        optimizer = request.optimizer_snapshot
        if optimizer is None:
            return snapshot_identity(configuration_sha256, engine_snapshot, None)
        _authenticate_optimizer(request, configuration, configuration_sha256)
        return snapshot_identity(
            configuration_sha256,
            engine_snapshot,
            optimizer.snapshot_identity_sha256,
        )
    except DiagnosticError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise DiagnosticError("diagnostic snapshot port is malformed") from error


class _OptimizerSnapshot(Protocol):
    @property
    def snapshot_identity_sha256(self) -> str: ...

    @property
    def configuration_sha256(self) -> str: ...

    @property
    def parameter_generation_id(self) -> str: ...

    @property
    def optimizer_variant_id(self) -> str: ...


def authenticate_optimizer_snapshot(
    optimizer: _OptimizerSnapshot,
    configuration_sha256: str,
    engine_generation: Callable[[], str],
    variant: Callable[[], str],
    mismatch_message: str,
) -> None:
    """Authenticate optional optimizer evidence in the original configuration/digest/join order."""

    require_sha256(optimizer.snapshot_identity_sha256, "diagnostic optimizer snapshot")
    if (
        optimizer.configuration_sha256 != configuration_sha256
        or optimizer.parameter_generation_id != engine_generation()
        or optimizer.optimizer_variant_id != variant()
    ):
        raise DiagnosticError(mismatch_message)


def _authenticate_optimizer(
    request: DiagnosticInspectionRequest,
    configuration: ConfigurationRecord,
    configuration_sha256: str,
) -> None:
    optimizer = request.optimizer_snapshot
    configured = configuration.optimizer_configuration
    if optimizer is None:
        raise DiagnosticError("diagnostic optimizer snapshot is absent")
    if configured is None:
        raise DiagnosticError("diagnostic optimizer evidence requires training configuration")
    authenticate_optimizer_snapshot(
        optimizer,
        configuration_sha256,
        lambda: request.engine_snapshot.parameter_generation_id,
        lambda: configured.optimizer_variant,
        "diagnostic engine and optimizer snapshots differ in configuration, generation, or variant",
    )


def evaluate_formula(request: DiagnosticFormulaRequest) -> DiagnosticFormulaEvaluation:
    if request.subject_id.level is DiagnosticLevel.PER_NEURON:
        return neuron_formulas.evaluate(request)
    if request.subject_id.level is DiagnosticLevel.PER_WEIGHT_BLOCK:
        return weight_formulas.evaluate(request)
    if request.subject_id.level is DiagnosticLevel.PER_LAYER:
        return layer_formulas.evaluate(request)
    raise DiagnosticError("diagnostic subject level is outside the closed registry")


def _metric(
    request: DiagnosticFormulaRequest,
    evaluation: DiagnosticFormulaEvaluation,
) -> DiagnosticMetric:
    return project_formula_metric(
        (request.subject_id, request.field),
        evaluation,
        FormulaMetricBindings(
            partial(evaluation_identity, request),
            request.field.provenance_class,
            DiagnosticMetric,
            "diagnostic formula output failed identity authentication",
        ),
    )
