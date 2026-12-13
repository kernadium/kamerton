"""Authenticated construction of observed and no-evidence formula cells."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import (
    DiagnosticEvidenceDisposition,
    DiagnosticProvenance,
    DiagnosticProvenanceClass,
    DiagnosticRawNumbers,
    DiagnosticUnavailableReason,
    DiagnosticUnavailableReasonCode,
)
from .errors import DiagnosticError
from .identities import evaluation_identity
from .snapshots import DiagnosticFormulaRequest


@dataclass(frozen=True, slots=True)
class DiagnosticFormulaEvaluation:
    """One complete private formula result awaiting report publication."""

    disposition: DiagnosticEvidenceDisposition
    raw_numbers: DiagnosticRawNumbers | None
    provenance: DiagnosticProvenance | None
    unavailable_reason: DiagnosticUnavailableReason | None
    evaluation_identity_sha256: str


def no_evidence(
    request: DiagnosticFormulaRequest,
    reason_code: DiagnosticUnavailableReasonCode,
) -> DiagnosticFormulaEvaluation:
    """Construct the exact structured-absence variant."""

    reason = DiagnosticUnavailableReason.from_code(reason_code)
    return _create(request, DiagnosticEvidenceDisposition.NO_EVIDENCE, None, None, reason)


def observe_engine(
    request: DiagnosticFormulaRequest,
    numbers: DiagnosticRawNumbers,
) -> DiagnosticFormulaEvaluation:
    """Bind a value derived only from the engine snapshot."""

    return _observed(
        request,
        numbers,
        DiagnosticProvenanceClass.ENGINE_SNAPSHOT,
        request.engine_snapshot.snapshot_identity_sha256,
    )


def observe_optimizer(
    request: DiagnosticFormulaRequest,
    numbers: DiagnosticRawNumbers,
) -> DiagnosticFormulaEvaluation:
    """Bind a value derived only from the optimizer snapshot."""

    optimizer = request.optimizer_snapshot
    if optimizer is None:
        raise DiagnosticError("optimizer evidence is not present")
    return _observed(
        request,
        numbers,
        DiagnosticProvenanceClass.OPTIMIZER_SNAPSHOT,
        optimizer.snapshot_identity_sha256,
    )


def observe_combined(
    request: DiagnosticFormulaRequest,
    numbers: DiagnosticRawNumbers,
) -> DiagnosticFormulaEvaluation:
    """Bind a value derived from both matching snapshots."""

    if request.optimizer_snapshot is None:
        raise DiagnosticError("optimizer evidence is not present")
    return _observed(
        request,
        numbers,
        DiagnosticProvenanceClass.ENGINE_AND_OPTIMIZER_SNAPSHOTS,
        request.snapshot_identity_sha256,
    )


def _observed(
    request: DiagnosticFormulaRequest,
    numbers: DiagnosticRawNumbers,
    provenance_class: DiagnosticProvenanceClass,
    source_sha256: str,
) -> DiagnosticFormulaEvaluation:
    provenance = DiagnosticProvenance(provenance_class, source_sha256)
    return _create(
        request,
        DiagnosticEvidenceDisposition.OBSERVED,
        numbers,
        provenance,
        None,
    )


def _create(
    request: DiagnosticFormulaRequest,
    disposition: DiagnosticEvidenceDisposition,
    numbers: DiagnosticRawNumbers | None,
    provenance: DiagnosticProvenance | None,
    reason: DiagnosticUnavailableReason | None,
) -> DiagnosticFormulaEvaluation:
    observed = numbers is not None and provenance is not None and reason is None
    absent = numbers is None and provenance is None and reason is not None
    if (
        not (observed or absent)
        or (disposition is DiagnosticEvidenceDisposition.OBSERVED) is not observed
    ):
        raise DiagnosticError("diagnostic disposition carries the wrong evidence variant")
    identity = evaluation_identity(request, disposition, numbers, provenance, reason)
    return DiagnosticFormulaEvaluation(disposition, numbers, provenance, reason, identity)
