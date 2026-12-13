"""Plain reference-only gradient-row allowances and their independent outcomes."""

from dataclasses import dataclass
from typing import final


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GradientRowAllowance:
    """Retain one reference-only bound before an engine candidate is observed."""

    row_index: int
    element_count: int
    reference_rms: float
    maximum_profile_rms_error: float
    storage_floor: float
    limit: float


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GradientRowDiagnostic:
    """Keep every logical row's independent result without aggregate rescue."""

    allowance: GradientRowAllowance
    error_rms: float | None
    passed: bool
