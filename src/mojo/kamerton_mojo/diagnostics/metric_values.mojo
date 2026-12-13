"""Owned diagnostic metric values; original contracts unchanged."""

from std.collections import (
    List,
)
from std.math import (
    isfinite,
)
from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DIAGNOSTIC_FIELD_CONTRACT_ID,
    DiagnosticNumericKind,
    DiagnosticEvidenceDisposition,
    DiagnosticUnavailableReason,
    DiagnosticField,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticSubject,
)


@fieldwise_init
struct DiagnosticRawValue(ImplicitlyCopyable):
    var _numeric_kind: DiagnosticNumericKind
    var _number: Float64
    var _count: UInt64

    @staticmethod
    def finite(value: Float64) raises DiagnosticError -> Self:
        if not isfinite(value):
            raise DiagnosticError.invalid_formula_result
        return Self(DiagnosticNumericKind.finite_number, value, 0)

    @staticmethod
    def unsigned(value: UInt64) -> Self:
        return Self(DiagnosticNumericKind.unsigned_count, 0.0, value)

    def numeric_kind(self) -> DiagnosticNumericKind:
        return self._numeric_kind

    def number(self) raises DiagnosticError -> Float64:
        if self._numeric_kind != DiagnosticNumericKind.finite_number:
            raise DiagnosticError.invalid_formula_result
        return self._number

    def count(self) raises DiagnosticError -> UInt64:
        if self._numeric_kind != DiagnosticNumericKind.unsigned_count:
            raise DiagnosticError.invalid_formula_result
        return self._count


struct DiagnosticMetric(Movable):
    var _subject: DiagnosticSubject
    var _field: DiagnosticField
    var _disposition: DiagnosticEvidenceDisposition
    var _values: List[DiagnosticRawValue]
    var _provenance_identity_sha256: String
    var _unavailable_reason: DiagnosticUnavailableReason
    var _evaluation_identity_sha256: String

    def __init__(
        out self,
        subject: DiagnosticSubject,
        field: DiagnosticField,
        disposition: DiagnosticEvidenceDisposition,
        values: List[DiagnosticRawValue],
        provenance_identity_sha256: String,
        unavailable_reason: DiagnosticUnavailableReason,
        evaluation_identity_sha256: String,
    ) raises DiagnosticError:
        if (
            (
                disposition == DiagnosticEvidenceDisposition.observed
                and (
                    UInt8(len(values)) != field.component_count()
                    or not _is_lowercase_sha256(provenance_identity_sha256)
                )
            )
            or (
                disposition == DiagnosticEvidenceDisposition.no_evidence
                and (len(values) != 0 or provenance_identity_sha256 != "")
            )
            or not _is_lowercase_sha256(evaluation_identity_sha256)
        ):
            raise DiagnosticError.invalid_formula_result
        for index in range(len(values)):
            if values[index].numeric_kind() != field.component_kind(
                UInt8(index)
            ):
                raise DiagnosticError.invalid_formula_result
        self._subject = subject
        self._field = field
        self._disposition = disposition
        self._values = values.copy()
        self._provenance_identity_sha256 = provenance_identity_sha256
        self._unavailable_reason = unavailable_reason
        self._evaluation_identity_sha256 = evaluation_identity_sha256

    def copy(self) raises DiagnosticError -> Self:
        return Self(
            self._subject,
            self._field,
            self._disposition,
            self._values,
            self._provenance_identity_sha256,
            self._unavailable_reason,
            self._evaluation_identity_sha256,
        )

    def subject(self) -> DiagnosticSubject:
        return self._subject

    def field(self) -> DiagnosticField:
        return self._field

    def disposition(self) -> DiagnosticEvidenceDisposition:
        return self._disposition

    def value_count(self) -> UInt8:
        return UInt8(len(self._values))

    def value_at(
        self, component_index: UInt8
    ) raises DiagnosticError -> DiagnosticRawValue:
        if component_index >= self.value_count():
            raise DiagnosticError.invalid_formula_result
        return self._values[Int(component_index)]

    def provenance_identity_sha256(self) -> String:
        return self._provenance_identity_sha256

    def unavailable_reason(
        self,
    ) raises DiagnosticError -> DiagnosticUnavailableReason:
        if self._disposition != DiagnosticEvidenceDisposition.no_evidence:
            raise DiagnosticError.invalid_formula_result
        return self._unavailable_reason

    def evaluation_identity_sha256(self) -> String:
        return self._evaluation_identity_sha256


struct DiagnosticInspection(Movable):
    var _configuration_sha256: String
    var _snapshot_identity_sha256: String
    var _inspection_identity_sha256: String
    var _metrics: List[DiagnosticMetric]

    def __init__(
        out self,
        configuration_sha256: String,
        snapshot_identity_sha256: String,
        inspection_identity_sha256: String,
        var metrics: List[DiagnosticMetric],
    ) raises DiagnosticError:
        if (
            not _is_lowercase_sha256(configuration_sha256)
            or not _is_lowercase_sha256(snapshot_identity_sha256)
            or not _is_lowercase_sha256(inspection_identity_sha256)
            or len(metrics) == 0
        ):
            raise DiagnosticError.invalid_identity
        self._configuration_sha256 = configuration_sha256
        self._snapshot_identity_sha256 = snapshot_identity_sha256
        self._inspection_identity_sha256 = inspection_identity_sha256
        self._metrics = metrics^

    def registry_version(self) -> String:
        return DIAGNOSTIC_FIELD_CONTRACT_ID

    def configuration_sha256(self) -> String:
        return self._configuration_sha256

    def snapshot_identity_sha256(self) -> String:
        return self._snapshot_identity_sha256

    def inspection_identity_sha256(self) -> String:
        return self._inspection_identity_sha256

    def metric_count(self) -> UInt64:
        return UInt64(len(self._metrics))

    def metric_at(
        self, metric_index: UInt64
    ) raises DiagnosticError -> DiagnosticMetric:
        if metric_index >= self.metric_count():
            raise DiagnosticError.invalid_formula_result
        return self._metrics[Int(metric_index)].copy()
