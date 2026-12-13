"""Consumer-owned read-only inputs accepted by diagnostics.inspect."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from kamerton_canonical.configuration import ConfigurationRecord
from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.diagnostics.raw.snapshot_values import (
    DiagnosticEngineEvidencePort,
    DiagnosticOptimizerEvidencePort,
    ImmutableNumericSeriesValues,
    matrix_value_at,
    matrix_values_match,
    require_numeric_series_values,
    require_optimizer_snapshot_values,
)

from .contracts import DiagnosticFieldDefinition, DiagnosticSubjectId
from .errors import DiagnosticError


class DiagnosticNeuronSignal(StrEnum):
    """Closed neuron signal identities."""

    ACTIVATION = "Activation"
    GRADIENT = "Gradient"
    GATE_PREACTIVATION = "GatePreactivation"


class DiagnosticLayerSignal(StrEnum):
    """Closed layer signal identities."""

    ACTIVATION = "Activation"
    ACTIVATION_GRADIENT = "ActivationGradient"


@dataclass(frozen=True, slots=True, init=False)
class DiagnosticNumericSeries(ImmutableNumericSeriesValues):
    """One immutable nonempty finite binary64 sequence."""

    values: tuple[float, ...]

    def __init__(self, values: tuple[float, ...]) -> None:
        require_numeric_series_values(
            values,
            ("diagnostic series must contain finite binary64 values",) * 2,
            DiagnosticError,
        )
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class DiagnosticNumericMatrix:
    """One immutable row-major matrix snapshot."""

    row_count: int
    column_count: int
    values: DiagnosticNumericSeries

    def __post_init__(self) -> None:
        if not matrix_values_match(
            self.row_count, self.column_count, self.values, DiagnosticNumericSeries
        ):
            raise DiagnosticError("diagnostic matrix values differ from positive extents")

    def at(self, row: int, column: int) -> float:
        return matrix_value_at(
            self.values,
            (self.row_count, self.column_count),
            (row, column),
            "diagnostic matrix coordinate is outside its extent",
            DiagnosticError,
        )


@dataclass(frozen=True, slots=True)
class DiagnosticOptimizerParameterSnapshot:
    """Decoded optimizer inputs; the diagnostics facade owns derived formulas."""

    first_moment: DiagnosticNumericSeries
    second_moment: DiagnosticNumericSeries
    first_beta_product: DiagnosticNumericSeries
    second_beta_product: DiagnosticNumericSeries
    uses_blockwise_q8: bool

    def __post_init__(self) -> None:
        require_optimizer_snapshot_values(
            self,
            DiagnosticNumericSeries,
            DiagnosticError,
            (
                "diagnostic optimizer inputs must be exact series",
                "diagnostic optimizer series extents differ",
                "diagnostic q8 marker must be an exact boolean",
                "diagnostic cohort products must be in [0,1]",
            ),
        )


class ReadOnlyDiagnosticEngineSnapshot(
    DiagnosticEngineEvidencePort[
        DiagnosticNumericSeries,
        DiagnosticNumericMatrix,
        DiagnosticNeuronSignal,
        DiagnosticLayerSignal,
    ],
    Protocol,
):
    """Narrow engine evidence surface containing no writable/backend object."""


class ReadOnlyDiagnosticOptimizerSnapshot(
    DiagnosticOptimizerEvidencePort[DiagnosticNumericSeries, DiagnosticOptimizerParameterSnapshot],
    Protocol,
):
    """Narrow optimizer evidence surface containing only decoded values."""


@dataclass(frozen=True, slots=True)
class DiagnosticInspectionRequest:
    """One configuration and its immutable read-only evidence ports."""

    configuration: ConfigurationRecord
    engine_snapshot: ReadOnlyDiagnosticEngineSnapshot
    optimizer_snapshot: ReadOnlyDiagnosticOptimizerSnapshot | None = None


@dataclass(frozen=True, slots=True)
class DiagnosticFormulaRequest:
    """One internal formula cell after request authentication."""

    configuration: ConfigurationRecord
    configuration_sha256: str
    parameter_plan: Sequence[ParameterDescriptor]
    snapshot_identity_sha256: str
    engine_snapshot: ReadOnlyDiagnosticEngineSnapshot
    optimizer_snapshot: ReadOnlyDiagnosticOptimizerSnapshot | None
    subject_id: DiagnosticSubjectId
    field: DiagnosticFieldDefinition
