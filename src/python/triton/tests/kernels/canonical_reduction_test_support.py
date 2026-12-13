"""TOL-001's accumulation limits for one canonical reduction, as the canonical kernel records it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kamerton_canonical.diagnostics.tolerance import derive_reduction_tolerance
from kamerton_canonical.diagnostics.tolerance_checks import ReductionTolerance
from kamerton_canonical.diagnostics.tolerance_numeric import (
    NumericComparisonDiagnostic,
    numeric_comparison_diagnostic,
)
from kamerton_canonical.kernels.numeric_trace import NumericTraceRecorder


@dataclass(frozen=True, slots=True)
class CanonicalReduction:
    """One canonical store and TOL-001's accumulation limits for the reduction behind it."""

    stored: np.ndarray
    tolerance: ReductionTolerance

    def diagnostic(self, candidate: object) -> NumericComparisonDiagnostic:
        """TOL-001's normwise verdict on one candidate store."""

        return numeric_comparison_diagnostic(
            comparison_id=self.tolerance.site,
            golden=self.stored.astype(np.float64),
            candidate=np.asarray(candidate, dtype=np.float64).reshape(self.stored.shape),
            absolute_limit=self.tolerance.absolute_near_zero_guard,
            relative_accumulation_limit=self.tolerance.relative_accumulation_limit,
        )


def recorded_tolerances(recorder: NumericTraceRecorder) -> dict[str, ReductionTolerance]:
    """TOL-001's limits for every reduction the canonical kernel recorded, by site."""

    return {item.site: derive_reduction_tolerance(item) for item in recorder.freeze().reductions}
