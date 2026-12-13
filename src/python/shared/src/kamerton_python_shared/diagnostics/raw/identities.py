"""Canonical little-endian identities for diagnostic evidence and reports."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from .contracts import (
    DiagnosticEvidenceDisposition,
    DiagnosticProvenance,
    DiagnosticRawNumbers,
    DiagnosticUnavailableReason,
)
from .snapshots import DiagnosticFormulaRequest


class DigestPort(Protocol):
    """Minimal digest writer shared with the runner snapshot adapter."""

    def update(self, payload: bytes) -> None: ...


class SnapshotSeries(Protocol):
    @property
    def values(self) -> tuple[float, ...]: ...


class SnapshotMatrix(Protocol):
    @property
    def row_count(self) -> int: ...

    @property
    def column_count(self) -> int: ...

    @property
    def values(self) -> SnapshotSeries: ...


class SnapshotSignal(Protocol):
    @property
    def value(self) -> str: ...


def append_engine_parameters(
    digest: DigestPort,
    parameters: tuple[SnapshotSeries, ...],
    gradients: tuple[SnapshotSeries | None, ...],
    losses: SnapshotSeries | None,
) -> None:
    """Retain original parameter→matching gradient→loss framing and ordering."""

    for index, parameter in enumerate(parameters):
        append_series(digest, f"parameter:{index}", parameter.values)
        gradient = gradients[index]
        if gradient is not None:
            append_series(digest, f"parameter_gradient:{index}", gradient.values)
    if losses is not None:
        append_series(digest, "per_sample_losses", losses.values)


def append_engine_signals(
    digest: DigestPort,
    role: str,
    signals: tuple[tuple[int, SnapshotSignal, SnapshotMatrix], ...],
) -> None:
    """Bind the actual retained signal order, without synthesizing missing evidence."""

    for ordinal, signal, matrix in signals:
        append_matrix(
            digest,
            f"{role}:{ordinal}:{signal.value}",
            matrix.row_count,
            matrix.column_count,
            matrix.values.values,
        )


def append_text(
    digest: DigestPort,
    value: str,
    refusal_message: str = "diagnostic identity text must be an exact string",
) -> None:
    """Bind exact UTF-8 text with an unambiguous terminator."""

    if type(value) is not str:
        raise TypeError(refusal_message)
    digest.update(value.encode("utf-8"))
    digest.update(b"\0")


def append_series(
    digest: DigestPort,
    label: str,
    values: Iterable[float],
    refusal_message: str = "diagnostic identity text must be an exact string",
) -> None:
    """Bind one named binary64 series in explicit little-endian order."""

    captured = tuple(values)
    append_text(digest, label, refusal_message)
    digest.update(struct.pack("<Q", len(captured)))
    for value in captured:
        digest.update(struct.pack("<d", value))


def append_matrix(
    digest: DigestPort, label: str, rows: int, columns: int, values: Iterable[float]
) -> None:
    append_matrix_values(digest, label, (rows, columns), values)


def append_matrix_values(
    digest: DigestPort,
    label: str,
    dimensions: tuple[int, int],
    values: Iterable[float],
    refusal_message: str = "diagnostic identity text must be an exact string",
) -> None:
    """Bind a named row-major matrix and its logical extents."""

    rows, columns = dimensions
    captured = tuple(values)
    append_text(digest, label, refusal_message)
    digest.update(struct.pack("<Q", rows))
    digest.update(struct.pack("<Q", columns))
    for value in captured:
        digest.update(struct.pack("<d", value))


def snapshot_identity(
    configuration_sha256: str,
    engine_snapshot_sha256: str,
    optimizer_snapshot_sha256: str | None,
) -> str:
    """Join immutable evidence identities without copying their payloads."""

    digest = hashlib.sha256()
    for item in (
        "kamerton.diagnostic-snapshot/v1",
        configuration_sha256,
        engine_snapshot_sha256,
        optimizer_snapshot_sha256 or "no_optimizer_snapshot",
    ):
        append_text(digest, item)
    return digest.hexdigest()


def evaluation_identity(
    request: DiagnosticFormulaRequest,
    disposition: DiagnosticEvidenceDisposition,
    raw_numbers: DiagnosticRawNumbers | None,
    provenance: DiagnosticProvenance | None,
    reason: DiagnosticUnavailableReason | None,
) -> str:
    """Bind one formula result using the cross-language enum spellings."""

    return evaluation_outcome_identity(
        EvaluationRequestIdentity(
            request.configuration_sha256,
            request.snapshot_identity_sha256,
            request.subject_id.canonical_identity,
            request.field,
        ),
        disposition is DiagnosticEvidenceDisposition.OBSERVED,
        raw_numbers,
        provenance,
        reason,
    )


class _NumericKindProjection(Protocol):
    @property
    def value(self) -> str: ...


class _ComponentProjection(Protocol):
    @property
    def identity(self) -> str: ...

    @property
    def numeric_kind(self) -> _NumericKindProjection: ...


class _FieldProjection(Protocol):
    @property
    def field_id(self) -> str: ...

    @property
    def formula_id(self) -> str: ...

    @property
    def components(self) -> tuple[_ComponentProjection, ...]: ...


class _RawValueProjection(Protocol):
    @property
    def numeric_kind(self) -> _NumericKindProjection: ...

    @property
    def number(self) -> float: ...

    @property
    def count(self) -> int: ...


class _RawNumbersProjection(Protocol):
    @property
    def values(self) -> tuple[_RawValueProjection, ...]: ...


class _ProvenanceIdentity(Protocol):
    @property
    def identity_sha256(self) -> str: ...


class _UnavailableReason(Protocol):
    @property
    def reason_code(self) -> str: ...

    @property
    def message(self) -> str: ...


@dataclass(frozen=True, slots=True)
class EvaluationRequestIdentity:
    configuration_sha256: str
    snapshot_sha256: str
    subject_identity: str
    field: _FieldProjection


def evaluation_outcome_identity(
    request: EvaluationRequestIdentity,
    observed: bool,
    raw_numbers: _RawNumbersProjection | None,
    provenance: _ProvenanceIdentity | None,
    reason: _UnavailableReason | None,
) -> str:
    """Project already admitted evidence once; callers retain native disposition checks."""

    return evaluation_fields_identity(
        DiagnosticEvaluationIdentityInputs(
            configuration_sha256=request.configuration_sha256,
            snapshot_sha256=request.snapshot_sha256,
            subject_identity=request.subject_identity,
            field=request.field,
            observed=observed,
            raw_numbers=raw_numbers,
            provenance_sha256=None if provenance is None else provenance.identity_sha256,
            reason=None if reason is None else (reason.reason_code, reason.message),
        )
    )


class _SubjectIdentity(Protocol):
    @property
    def canonical_identity(self) -> str: ...


class _MetricIdentity(Protocol):
    @property
    def subject_id(self) -> _SubjectIdentity: ...

    @property
    def field(self) -> _FieldProjection: ...

    @property
    def evaluation_identity_sha256(self) -> str: ...


@dataclass(frozen=True, slots=True)
class DiagnosticEvaluationIdentityInputs:
    """Already admitted cell values; this record has no numerical or admission authority."""

    configuration_sha256: str
    snapshot_sha256: str
    subject_identity: str
    field: _FieldProjection
    observed: bool
    raw_numbers: _RawNumbersProjection | None
    provenance_sha256: str | None
    reason: tuple[str, str] | None


def evaluation_fields_identity(inputs: DiagnosticEvaluationIdentityInputs) -> str:
    """Bind already admitted native/family result values with one wire implementation."""

    digest = hashlib.sha256()
    for item in (
        "kamerton.diagnostic-formula-evaluation/v1",
        inputs.configuration_sha256,
        inputs.snapshot_sha256,
        inputs.subject_identity,
        inputs.field.field_id,
        inputs.field.formula_id,
        "Observed" if inputs.observed else "NoEvidence",
        inputs.provenance_sha256 if inputs.provenance_sha256 is not None else "no_evidence",
        inputs.reason[0] if inputs.reason is not None else "evidence_available",
        inputs.reason[1] if inputs.reason is not None else "evidence_available",
    ):
        append_text(digest, item)
    for index, component in enumerate(inputs.field.components):
        append_text(digest, component.identity)
        append_text(
            digest,
            "FiniteNumber" if component.numeric_kind.value == "finite_number" else "UnsignedCount",
        )
        if inputs.raw_numbers is not None:
            raw = inputs.raw_numbers.values[index]
            digest.update(
                struct.pack("<d", raw.number)
                if raw.numeric_kind.value == "finite_number"
                else struct.pack("<Q", raw.count)
            )
    return digest.hexdigest()


def inspection_identity(
    registry_version: str,
    configuration_sha256: str,
    snapshot_sha256: str,
    metrics: tuple[_MetricIdentity, ...],
) -> str:
    """Bind the complete ordered diagnostic report."""

    return inspection_values_identity(
        registry_version,
        configuration_sha256,
        snapshot_sha256,
        (
            (
                metric.subject_id.canonical_identity,
                metric.field.field_id,
                metric.evaluation_identity_sha256,
            )
            for metric in metrics
        ),
    )


def inspection_values_identity(
    registry_version: str,
    configuration_sha256: str,
    snapshot_sha256: str,
    cells: Iterable[tuple[str, str, str]],
) -> str:
    """Hash the exact cell order after engine-owned metric admission."""

    digest = hashlib.sha256()
    for item in (
        "kamerton.diagnostic-inspection/v1",
        registry_version,
        configuration_sha256,
        snapshot_sha256,
    ):
        append_text(digest, item)
    for subject, field, evaluation in cells:
        append_text(digest, subject)
        append_text(digest, field)
        append_text(digest, evaluation)
    return digest.hexdigest()
