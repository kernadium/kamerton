"""Immutable values published by the Shared Python-family diagnostic inspection."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from kamerton_python_shared.configuration.identity_metadata import require_lower_sha256

from .errors import DiagnosticError


class DiagnosticLevel(StrEnum):
    """Closed subject categories in registry order."""

    PER_NEURON = "per_neuron"
    PER_WEIGHT_BLOCK = "per_weight_block"
    PER_LAYER = "per_layer"


class DiagnosticProvenanceClass(StrEnum):
    """Closed combinations of immutable source snapshots."""

    ENGINE_SNAPSHOT = "engine_snapshot"
    OPTIMIZER_SNAPSHOT = "optimizer_snapshot"
    ENGINE_AND_OPTIMIZER_SNAPSHOTS = "engine_and_optimizer_snapshots"


class DiagnosticNumericKind(StrEnum):
    """Closed raw result variants."""

    FINITE_NUMBER = "finite_number"
    UNSIGNED_COUNT = "unsigned_count"


class DiagnosticEvidenceDisposition(StrEnum):
    """A registry cell is observed or carries a structured absence reason."""

    OBSERVED = "observed"
    NO_EVIDENCE = "no_evidence"


class DiagnosticUnavailableReasonCode(StrEnum):
    """Closed absence reasons for required raw inputs."""

    ACTIVATION_SOURCE_UNAVAILABLE = "activation_source_unavailable"
    GRADIENT_SOURCE_UNAVAILABLE = "gradient_source_unavailable"
    LOSS_SOURCE_UNAVAILABLE = "loss_source_unavailable"
    GATE_SOURCE_UNAVAILABLE = "gate_source_unavailable"
    PARAMETER_SOURCE_UNAVAILABLE = "parameter_source_unavailable"
    UPDATE_SOURCE_UNAVAILABLE = "update_source_unavailable"
    OPTIMIZER_MOMENT_SOURCE_UNAVAILABLE = "optimizer_moment_source_unavailable"
    QUANTIZATION_SOURCE_UNAVAILABLE = "quantization_source_unavailable"


_REASON_MESSAGES = {
    DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE: (
        "The authenticated activation snapshot does not contain this required value."
    ),
    DiagnosticUnavailableReasonCode.GRADIENT_SOURCE_UNAVAILABLE: (
        "The authenticated gradient snapshot does not contain this required value."
    ),
    DiagnosticUnavailableReasonCode.LOSS_SOURCE_UNAVAILABLE: (
        "The authenticated per-sample loss snapshot does not contain this required value."
    ),
    DiagnosticUnavailableReasonCode.GATE_SOURCE_UNAVAILABLE: (
        "The authenticated gate snapshot does not contain this required value."
    ),
    DiagnosticUnavailableReasonCode.PARAMETER_SOURCE_UNAVAILABLE: (
        "The authenticated parameter snapshot does not contain this required value."
    ),
    DiagnosticUnavailableReasonCode.UPDATE_SOURCE_UNAVAILABLE: (
        "The authenticated gradient or optimizer snapshot cannot form this hypothetical update."
    ),
    DiagnosticUnavailableReasonCode.OPTIMIZER_MOMENT_SOURCE_UNAVAILABLE: (
        "The authenticated optimizer snapshot does not contain this required moment."
    ),
    DiagnosticUnavailableReasonCode.QUANTIZATION_SOURCE_UNAVAILABLE: (
        "This parameter is not q8-backed or its authenticated q8 codebook is unavailable."
    ),
}


def unavailable_reason_message(reason: str) -> str:
    """The one message roster used in authenticated no-evidence identities."""

    return _REASON_MESSAGES[DiagnosticUnavailableReasonCode(reason)]


class _NumericKindValue[Kind](Protocol):
    @property
    def numeric_kind(self) -> Kind: ...


def require_raw_result_schema[Kind](
    components: tuple[_NumericKindValue[Kind], ...],
    values: tuple[_NumericKindValue[Kind], ...],
    messages: tuple[str, str],
    refusal: Callable[[str], Exception],
) -> None:
    """Preserve ordered arity/kind admission with native kinds and refusal text."""

    if type(values) is not tuple or len(values) != len(components):
        raise refusal(messages[0])
    if any(
        value.numeric_kind is not component.numeric_kind
        for value, component in zip(values, components, strict=True)
    ):
        raise refusal(messages[1])


def subject_canonical_identity(level: str, primary: int, member: int | None) -> str:
    """Render the sole authenticated subject coordinate representation."""

    suffix = "" if member is None else f":{member}"
    return f"{level}:{primary}{suffix}"


def require_sha256(value: object, role: str) -> str:
    """Authenticate the lexical form shared by every diagnostic identity."""

    return require_lower_sha256(
        value, DiagnosticError, f"{role} identity must be lowercase SHA-256"
    )


def require_component_metadata(
    identity: str, numeric_kind: object, kind_type: type[object], kind_message: str
) -> None:
    """Keep component validation order and each native registry's exact kind."""

    if type(identity) is not str or not identity:
        raise DiagnosticError("diagnostic component identity must be nonempty")
    if type(numeric_kind) is not kind_type:
        raise DiagnosticError(kind_message)


def require_subject_coordinates(
    coordinates: tuple[object, int, int | None],
    levels: tuple[type[object], object],
    message: str,
) -> None:
    """Check the common coordinate law against the caller's exact level enum."""

    level, primary, member = coordinates
    level_type, layer_level = levels
    member_matches = member is None if level is layer_level else type(member) is int and member >= 0
    if (
        type(level) is not level_type
        or type(primary) is not int
        or primary < 0
        or not member_matches
    ):
        raise DiagnosticError(message)


@dataclass(frozen=True, slots=True)
class DiagnosticComponentDefinition:
    """One named, typed output component."""

    identity: str
    numeric_kind: DiagnosticNumericKind

    def __post_init__(self) -> None:
        require_component_metadata(
            self.identity,
            self.numeric_kind,
            DiagnosticNumericKind,
            "diagnostic component kind is outside the registry",
        )


@dataclass(frozen=True, slots=True)
class DiagnosticFieldDefinition:
    """One registered raw formula and its result schema."""

    field_id: str
    level: DiagnosticLevel
    formula_id: str
    provenance_class: DiagnosticProvenanceClass
    components: tuple[DiagnosticComponentDefinition, ...]

    def __post_init__(self) -> None:
        identities = tuple(component.identity for component in self.components)
        if (
            type(self.field_id) is not str
            or not self.field_id.startswith("diagnostics.raw.v1.")
            or type(self.formula_id) is not str
            or not self.formula_id.startswith("diagnostics.formula.v1.")
            or type(self.level) is not DiagnosticLevel
            or type(self.provenance_class) is not DiagnosticProvenanceClass
            or type(self.components) is not tuple
            or not self.components
            or len(set(identities)) != len(identities)
        ):
            raise DiagnosticError("diagnostic field is outside the closed raw-v1 registry")


@dataclass(frozen=True, slots=True)
class DiagnosticRawValue:
    """One finite binary64 number or nonnegative integer count."""

    numeric_kind: DiagnosticNumericKind
    number: float = 0.0
    count: int = 0

    def __post_init__(self) -> None:
        finite = (
            self.numeric_kind is DiagnosticNumericKind.FINITE_NUMBER
            and type(self.number) is float
            and math.isfinite(self.number)
            and self.count == 0
        )
        unsigned = (
            self.numeric_kind is DiagnosticNumericKind.UNSIGNED_COUNT
            and type(self.count) is int
            and self.count >= 0
            and self.number == 0.0
        )
        if not (finite or unsigned):
            raise DiagnosticError("diagnostic raw value does not match its numeric kind")

    @classmethod
    def finite(cls, value: float) -> DiagnosticRawValue:
        return cls(DiagnosticNumericKind.FINITE_NUMBER, number=value)

    @classmethod
    def unsigned(cls, value: int) -> DiagnosticRawValue:
        return cls(DiagnosticNumericKind.UNSIGNED_COUNT, count=value)


@dataclass(frozen=True, slots=True)
class DiagnosticRawNumbers:
    """Ordered raw values authenticated against one field definition."""

    values: tuple[DiagnosticRawValue, ...]

    @classmethod
    def create(
        cls, field: DiagnosticFieldDefinition, values: tuple[DiagnosticRawValue, ...]
    ) -> DiagnosticRawNumbers:
        """Retain the Triton public constructor's exact ordered-schema refusals."""

        return cls._from_schema(
            field,
            values,
            (
                "diagnostic result arity disagrees with its component registry",
                "diagnostic result kind disagrees with its ordered component",
            ),
        )

    @classmethod
    def bind(
        cls,
        field: DiagnosticFieldDefinition,
        values: tuple[DiagnosticRawValue, ...],
    ) -> DiagnosticRawNumbers:
        return cls._from_schema(
            field,
            values,
            (
                "diagnostic result arity differs from the field registry",
                "diagnostic result kind differs from the field registry",
            ),
        )

    @classmethod
    def _from_schema(
        cls,
        field: DiagnosticFieldDefinition,
        values: tuple[DiagnosticRawValue, ...],
        messages: tuple[str, str],
    ) -> DiagnosticRawNumbers:
        require_raw_result_schema(field.components, values, messages, DiagnosticError)
        return cls(values)


@dataclass(frozen=True, slots=True)
class DiagnosticUnavailableReason:
    """Structured absence; omission and null never substitute for this variant."""

    value: DiagnosticUnavailableReasonCode
    reason_code: str
    message: str

    @classmethod
    def from_code(cls, code: DiagnosticUnavailableReasonCode) -> DiagnosticUnavailableReason:
        if type(code) is not DiagnosticUnavailableReasonCode:
            raise DiagnosticError("diagnostic absence reason is outside the registry")
        return cls(code, code.value, unavailable_reason_message(code.value))


@dataclass(frozen=True, slots=True)
class DiagnosticProvenance:
    """Authenticated source of one observed formula cell."""

    provenance_class: DiagnosticProvenanceClass
    identity_sha256: str

    def __post_init__(self) -> None:
        if type(self.provenance_class) is not DiagnosticProvenanceClass:
            raise DiagnosticError("diagnostic provenance class is outside the registry")
        require_sha256(self.identity_sha256, "diagnostic provenance")


@dataclass(frozen=True, slots=True)
class DiagnosticSubjectId:
    """Stable coordinate in the deterministic subject roster."""

    level: DiagnosticLevel
    primary_ordinal: int
    member_ordinal: int | None

    def __post_init__(self) -> None:
        require_subject_coordinates(
            (self.level, self.primary_ordinal, self.member_ordinal),
            (DiagnosticLevel, DiagnosticLevel.PER_LAYER),
            "diagnostic subject coordinate differs from its level",
        )

    @property
    def canonical_identity(self) -> str:
        return subject_canonical_identity(
            self.level.value, self.primary_ordinal, self.member_ordinal
        )


@dataclass(frozen=True, slots=True)
class DiagnosticMetric:
    """One complete registered observed or no-evidence cell."""

    subject_id: DiagnosticSubjectId
    field: DiagnosticFieldDefinition
    disposition: DiagnosticEvidenceDisposition
    raw_numbers: DiagnosticRawNumbers | None
    provenance: DiagnosticProvenance | None
    unavailable_reason: DiagnosticUnavailableReason | None
    evaluation_identity_sha256: str


@dataclass(frozen=True, slots=True)
class DiagnosticInspection:
    """Complete immutable raw diagnostic report."""

    registry_version: str
    configuration_sha256: str
    snapshot_identity_sha256: str
    metrics: tuple[DiagnosticMetric, ...]
    inspection_identity_sha256: str
