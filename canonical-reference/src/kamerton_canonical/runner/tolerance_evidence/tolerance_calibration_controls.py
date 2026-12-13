"""The retained finite stored-control recipe, without model execution or admission."""

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, cast, final

import numpy as np
import rfc8785

from ...data_type import Float64Tensor, immutable_float64_tensor, store_float_tensor
from ...diagnostics.gradient_row_tolerance import GradientRowDiagnostic
from ...diagnostics.tolerance_asset_records import ComparisonToleranceAsset
from ...diagnostics.tolerance_calibration_records import calibrated_record_values
from ...diagnostics.tolerance_numeric import (
    NumericComparisonDiagnostic,
    compare_gradient_rows,
    numeric_comparison_diagnostic,
    require_gradient_rows,
)
from ...errors import CanonicalReferenceError
from ...kernels.tolerance_arithmetic import TOLERANCE_PROFILES
from ...tensorpack import TensorDType, TensorRecord
from .tolerance_projection import ProjectedNumericRole
from .tolerance_variants import (
    ProposedBfloat16Count,
    ProposedComparisonBinding,
    compare_proposed_tensor,
)

_BF16_INFINITY_MAGNITUDE_WORD = 0x7F80
_BF16_MAX_FINITE_MAGNITUDE_WORD = 0x7F7F
_LOCALIZED_CONTROL_LABEL = "localized_median_factor1.05"
_COUNT_CONTROL_LABELS = frozenset({"full_direct_fp64_truncation", "full_store_1ulp_count_plus_one"})


@dataclass(frozen=True, slots=True)
class StoredCalibrationControl:
    """Actual candidate bits and separate whole-tensor, row and count outcomes."""

    label: str
    candidate: TensorRecord
    diagnostic: NumericComparisonDiagnostic
    rows: tuple[GradientRowDiagnostic, ...]
    maximum_corruption: float
    adequate_localized: bool
    strict_count_discrimination: bool | None
    qualification: str
    exceeds_elementwise_margin: bool = False


@dataclass(frozen=True, slots=True)
class CalibrationControlOutcomes:
    """No successful admission is inferred from executing the fixed control recipe."""

    positive_class: str
    positive: NumericComparisonDiagnostic
    positive_rows: tuple[GradientRowDiagnostic, ...]
    controls: tuple[StoredCalibrationControl, ...]
    elementwise_limit: float | None = None
    coverage_5pct: float | None = None
    median_nonzero_flat_index: int | None = None
    admitted_under_16x_margin: bool = False
    admitted_under_1p1x_indicator: bool = False


def calibration_control_outcome_data(
    role: ProjectedNumericRole, controls: CalibrationControlOutcomes
) -> tuple[bytes, ...]:
    """Compare complete original numeric outcomes, independent of timing or provenance."""
    return tuple(
        rfc8785.dumps(
            cast(
                Any,
                {
                    "label": item.label,
                    "diagnostic": asdict(item.diagnostic),
                    "S": item.maximum_corruption,
                    "E_inf": None if role.allowance is None else role.allowance.maximum_store_error,
                    "adequate": item.adequate_localized,
                    "exceeds_1p1_e_inf": item.exceeds_elementwise_margin,
                    "rms_passed": "normwise_limit" not in item.diagnostic.failure_reason_ids,
                    "elementwise_passed": "elementwise_limit"
                    not in item.diagnostic.failure_reason_ids,
                    "count_passed": "bf16_mismatch_count" not in item.diagnostic.failure_reason_ids,
                },
            )
        )
        for item in controls.controls
    )


def stored_control_tensor(base: TensorRecord, values: Float64Tensor) -> TensorRecord:
    """Apply the declared store to one control candidate, preserving its tensor contract."""
    numeric = immutable_float64_tensor(values.astype(np.float64))
    stored = store_float_tensor(numeric, "bf16" if base.dtype is TensorDType.BF16 else "fp32")
    raw = (
        (stored.view(np.uint32) >> np.uint32(16)).astype("<u2").tobytes()
        if base.dtype is TensorDType.BF16
        else stored.astype("<f4").tobytes()
    )
    return replace(base, payload=raw)


def _direct_truncation(base: TensorRecord, pre_round: TensorRecord) -> TensorRecord:
    """The exact retained full-direct-FP64 recipe; never truncate an FP32 intermediate."""
    if (pre_round.name, pre_round.dtype, pre_round.shape) != (
        base.name,
        TensorDType.FP64,
        base.shape,
    ):
        raise CanonicalReferenceError("full-store control requires its own FP64 pre-round role")
    values = np.frombuffer(pre_round.payload, dtype="<f8").reshape(pre_round.shape)
    if (
        not bool(np.isfinite(values).all())
        or stored_control_tensor(base, values).payload != base.payload
    ):
        raise CanonicalReferenceError("full-store control pre-round does not close canonical store")
    words = []
    for value in values.flat:
        scalar = float(value)
        sign = 0x8000 if math.copysign(1.0, scalar) < 0 else 0
        magnitude = abs(scalar)
        if magnitude < 2.0**-126:
            code = int(math.ldexp(magnitude, 133))
        else:
            fraction, exponent = math.frexp(magnitude)
            code = ((exponent + 126) << 7) | (int(math.ldexp(fraction, 8)) - 128)
        if not 0 <= code < _BF16_INFINITY_MAGNITUDE_WORD:
            raise CanonicalReferenceError("full-store control truncation is not finite")
        words.append(sign | code)
    return replace(base, payload=np.asarray(words, dtype="<u2").tobytes())


def median_nonzero_flat_index(values: Float64Tensor) -> int | None:
    """Select the pre-registered lower-median non-zero index ordered by (|C_i|, i)."""
    magnitudes = np.abs(values.reshape(-1))
    nonzero = np.flatnonzero(magnitudes > 0.0)
    if nonzero.size == 0:
        return None
    order = np.lexsort((nonzero, magnitudes[nonzero]))
    return int(nonzero[int(order[(order.size - 1) // 2])])


def five_percent_coverage(values: Float64Tensor, elementwise_limit: float) -> float:
    """Fraction of elements where a 5% single-element fault exceeds L_inf."""
    return float(np.count_nonzero(np.abs(0.05 * values) > elementwise_limit) / values.size)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _ControlSpecimen:
    label: str
    candidate: TensorRecord


def _bf16_count_specimen(
    canonical: TensorRecord,
    pre_round: TensorRecord | None,
    owner: ComparisonToleranceAsset | None,
    count: ProposedBfloat16Count | None,
) -> _ControlSpecimen:
    if pre_round is None:
        raise CanonicalReferenceError("BF16 role is missing its full-store control pre-round input")
    truncated = _direct_truncation(canonical, pre_round)
    if truncated.payload != canonical.payload or owner is None or count is None:
        return _ControlSpecimen(label="full_direct_fp64_truncation", candidate=truncated)
    exempt = frozenset(owner.cancellation_exempt_flat_indices)
    words = np.frombuffer(canonical.payload, dtype="<u2").copy()
    ordered = [index for index in range(words.size) if index not in exempt]
    ordered.extend(index for index in range(words.size) if index in exempt)
    if len(ordered) < count.permitted_count + 1:
        return _ControlSpecimen(label="full_direct_fp64_truncation", candidate=truncated)
    for index in ordered[: count.permitted_count + 1]:
        word = int(words[index])
        sign, magnitude = word & 0x8000, word & 0x7FFF
        if magnitude >= _BF16_INFINITY_MAGNITUDE_WORD:
            raise CanonicalReferenceError("bf16 count control requires finite canonical words")
        step = -1 if magnitude == _BF16_MAX_FINITE_MAGNITUDE_WORD else 1
        words[index] = np.uint16(sign | (magnitude + step))
    return _ControlSpecimen(
        label="full_store_1ulp_count_plus_one",
        candidate=replace(canonical, payload=words.tobytes()),
    )


def calibration_control_specimens(
    role: ProjectedNumericRole,
    pre_round: TensorRecord | None,
    *,
    owner: ComparisonToleranceAsset | None = None,
    count: ProposedBfloat16Count | None = None,
) -> tuple[tuple[str, TensorRecord], ...]:
    """Build the fixed gross, pre-registered median localized, exact and count controls."""
    canonical = dict(role.records)["C"]
    if role.exact_kind is not None:
        words = np.frombuffer(
            canonical.payload, dtype="<u2" if canonical.dtype is TensorDType.BF16 else "<u4"
        ).copy()
        words[0] = words[0] ^ 1 if role.exact_kind == "cohort" else 1
        result = [
            (
                "cohort_exact_corruption"
                if role.exact_kind == "cohort"
                else "exact_zero_corruption",
                replace(canonical, payload=words.tobytes()),
            )
        ]
    else:
        values = calibrated_record_values(canonical)[0]
        result = [
            (label, stored_control_tensor(canonical, values * factor))
            for label, factor in (("double", 2.0), ("zero", 0.0), ("sign_flip", -1.0))
        ]
        if role.allowance is not None and role.allowance.maximum_store_error > 0:
            median_index = median_nonzero_flat_index(values)
            if median_index is not None:
                localized = values.copy()
                localized.flat[median_index] = float(localized.flat[median_index]) * 1.05
                result.append(
                    (_LOCALIZED_CONTROL_LABEL, stored_control_tensor(canonical, localized))
                )
    if canonical.dtype is TensorDType.BF16:
        count_specimen = _bf16_count_specimen(canonical, pre_round, owner, count)
        result.append((count_specimen.label, count_specimen.candidate))
    return tuple(result)


def _comparison(
    role: ProjectedNumericRole,
    candidate: TensorRecord,
    owner: ComparisonToleranceAsset | None,
    count: ProposedBfloat16Count | None,
) -> tuple[NumericComparisonDiagnostic, tuple[GradientRowDiagnostic, ...]]:
    stores = dict(role.records)
    canonical, center = stores["C"], stores["H1"]
    expected, codes = calibrated_record_values(center)
    observed, observed_codes = calibrated_record_values(candidate)
    if role.allowance is None:
        result = numeric_comparison_diagnostic(
            comparison_id=candidate.name,
            golden=expected,
            candidate=observed,
            absolute_limit=0.0,
            relative_accumulation_limit=None,
        )
        if result.passed != (center.payload == candidate.payload):
            raise CanonicalReferenceError("exact cohort raw bits and numeric control disagree")
    else:
        result = compare_proposed_tensor(
            calibrated_record_values(canonical)[0],
            expected,
            observed,
            role.allowance,
            ProposedComparisonBinding(
                candidate.name if owner is None else owner.comparison_id,
                owner,
                codes,
                observed_codes,
                None if count is None else count.permitted_count,
            ),
        )
    rows = compare_gradient_rows(expected, observed, role.row_bounds) if role.row_bounds else ()
    if rows:
        result = require_gradient_rows(result, rows)
    return result, rows


def _evaluate_control_specimen(
    role: ProjectedNumericRole,
    specimen: tuple[str, TensorRecord],
    canonical_values: Float64Tensor,
    owner: ComparisonToleranceAsset | None,
    count: ProposedBfloat16Count | None,
) -> StoredCalibrationControl:
    mutation, candidate = specimen
    canonical = dict(role.records)["C"]
    expected_identity = (canonical.name, canonical.dtype, canonical.shape)
    if (candidate.name, candidate.dtype, candidate.shape) != expected_identity:
        raise CanonicalReferenceError("fixed specimen stored role differs")
    diagnostic, rows = _comparison(role, candidate, owner, count)
    size = float(np.max(np.abs(calibrated_record_values(candidate)[0] - canonical_values)))
    spread = 0.0 if role.allowance is None else role.allowance.maximum_store_error
    changed = candidate.payload != canonical.payload and spread > 0
    adequate = changed and size >= 16.0 * spread
    exceeds = changed and size > 1.10 * spread
    strict = None
    if mutation in _COUNT_CONTROL_LABELS:
        if count is None or diagnostic.bf16_mismatch_count is None:
            raise CanonicalReferenceError("full-store control lacks observed mismatch count")
        strict = diagnostic.bf16_mismatch_count > count.permitted_count
    qualification = (
        "no_evidence/inadequate-localized"
        if mutation == _LOCALIZED_CONTROL_LABEL and not adequate
        else "no_evidence/count-not-strict"
        if strict is False
        else "missed-bug"
        if diagnostic.passed
        else "rejected"
    )
    return StoredCalibrationControl(
        label=mutation,
        candidate=candidate,
        diagnostic=diagnostic,
        rows=rows,
        maximum_corruption=size,
        adequate_localized=adequate,
        strict_count_discrimination=strict,
        qualification=qualification,
        exceeds_elementwise_margin=exceeds,
    )


def evaluate_stored_calibration_controls(
    role: ProjectedNumericRole,
    *,
    owner: ComparisonToleranceAsset | None,
    count: ProposedBfloat16Count | None,
    pre_round: TensorRecord | None,
    fixed_specimens: tuple[tuple[str, TensorRecord], ...] | None = None,
) -> CalibrationControlOutcomes:
    """Replay the fixed retained recipe; an inadequate or missed specimen stays explicit."""
    stores = dict(role.records)
    canonical, center = stores["C"], stores["H1"]
    if (canonical.dtype is TensorDType.BF16) != (owner is not None and count is not None):
        raise CanonicalReferenceError("stored controls lack their actual owning discrete data")
    positive, positive_rows = _comparison(role, canonical, owner, count)
    label = (
        "exact-inapplicable"
        if role.exact_kind is not None
        else "identity-only"
        if canonical.payload == center.payload
        else "variant-equal-nonidentity"
        if any(canonical.payload == stores[profile].payload for profile in TOLERANCE_PROFILES)
        else "held-out-nonidentity"
    )
    values = calibrated_record_values(canonical)[0]
    limit = positive.max_abs_limit
    coverage = None if limit is None else five_percent_coverage(values, limit)
    median_index = None if role.exact_kind is not None else median_nonzero_flat_index(values)
    specimens = (
        calibration_control_specimens(role, pre_round, owner=owner, count=count)
        if fixed_specimens is None
        else fixed_specimens
    )
    if not specimens or len({name for name, _ in specimens}) != len(specimens):
        raise CanonicalReferenceError("stored controls have missing or duplicated fixed specimens")
    results = tuple(
        _evaluate_control_specimen(role, item, values, owner, count) for item in specimens
    )
    positive_ok = positive.passed and all(row.passed for row in positive_rows)
    admitted_16x = positive_ok and all(item.qualification == "rejected" for item in results)
    admitted_1p1x = positive_ok and all(
        item.qualification == "rejected"
        or (
            item.label == _LOCALIZED_CONTROL_LABEL
            and item.exceeds_elementwise_margin
            and not item.diagnostic.passed
        )
        for item in results
    )
    return CalibrationControlOutcomes(
        positive_class=label,
        positive=positive,
        positive_rows=positive_rows,
        controls=results,
        elementwise_limit=limit,
        coverage_5pct=coverage,
        median_nonzero_flat_index=median_index,
        admitted_under_16x_margin=admitted_16x,
        admitted_under_1p1x_indicator=admitted_1p1x,
    )
