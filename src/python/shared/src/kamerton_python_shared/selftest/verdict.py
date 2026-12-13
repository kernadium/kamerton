"""Wire-only closed selftest projection; shared after python_iree's first JAX consumer.

No arithmetic, engine output, tolerance limit or numerical verdict is produced.
"""

import math
from dataclasses import fields
from typing import Any

import rfc8785
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
)
from kamerton_canonical.diagnostics.tolerance_comparison import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonResult,
    ToleranceComparisonVerdict,
)

_FLOAT_FIELDS = (
    "reference_norm",
    "error_norm",
    "absolute_limit",
    "effective_limit",
    "maximum_absolute_error",
    "maximum_finite_relative_error",
)
_OPTIONAL_NONNEGATIVE_FLOAT_FIELDS = ("relative_limit", "max_abs_limit")
_OPTIONAL_COUNT_FIELDS = (
    "first_violating_flat_index",
    "bf16_mismatch_count",
    "bf16_permitted_mismatch_count",
    "maximum_nonexempt_bf16_code_distance",
)
_DIAGNOSTIC_FIELDS = frozenset(
    (
        "comparison_id",
        "passed",
        *_FLOAT_FIELDS,
        *_OPTIONAL_NONNEGATIVE_FLOAT_FIELDS,
        *_OPTIONAL_COUNT_FIELDS,
        "failure_reason_ids",
        "elementwise_violation",
    )
)
_CALIBRATED_FIELDS = _DIAGNOSTIC_FIELDS | frozenset(
    (
        "role_identity",
        "center_payload_sha256",
        "canonical_payload_sha256",
        "reference_l2_norm",
        "error_l2_norm",
        "maximum_profile_rms_error",
        "maximum_profile_store_error",
        "profile_margin",
        "observed_margin",
        "storage_floor",
        "element_count",
        "disclosures",
    )
)
_GRADIENT_ROW_FIELDS = _DIAGNOSTIC_FIELDS | frozenset(
    ("whole_tensor", "row_comparisons", "discrimination_status")
)
_EXACT_RECORD_FIELDS: dict[type[NumericComparisonDiagnostic], frozenset[str]] = {
    NumericComparisonDiagnostic: _DIAGNOSTIC_FIELDS,
    CalibratedComparisonDiagnostic: _CALIBRATED_FIELDS,
}


def _require_status(value: object, choices: tuple[str, ...]) -> None:
    if type(value) is not str or value not in choices:
        raise ValueError("canonical verdict status is outside the wire enum")


def _strings(value: object) -> list[str]:
    if type(value) is not tuple or any(type(item) is not str or not item for item in value):
        raise ValueError("canonical verdict reason IDs must be an exact nonempty-string tuple")
    return list(value)


def _require_finite_float(value: object, *, nonnegative: bool) -> float:
    if type(value) is not float or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError("canonical comparison floating member is invalid")
    return value


def _elementwise_violation(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if (
        not NumericComparisonDiagnostic.is_elementwise_violation(value)
        or type(value.flat_index) is not int
        or value.flat_index < 0
        or type(value.element_index) is not tuple
        or any(type(axis) is not int or axis < 0 for axis in value.element_index)
    ):
        raise ValueError("canonical elementwise violation must use valid typed indices")
    return {
        "flat_index": value.flat_index,
        "element_index": list(value.element_index),
        "expected": _require_finite_float(value.expected, nonnegative=False),
        "actual": _require_finite_float(value.actual, nonnegative=False),
        "absolute_error": _require_finite_float(value.absolute_error, nonnegative=True),
        "limit": _require_finite_float(value.limit, nonnegative=True),
    }


def _diagnostic(value: NumericComparisonDiagnostic) -> dict[str, Any]:
    """Copy the closed typed members without recomputing or coercing any number."""
    expected_fields = (
        _GRADIENT_ROW_FIELDS
        if NumericComparisonDiagnostic.is_gradient_row_diagnostic(value)
        else _EXACT_RECORD_FIELDS.get(type(value))
    )
    if expected_fields is None or (
        frozenset(item.name for item in fields(value)) != expected_fields
        or type(value.comparison_id) is not str
        or not value.comparison_id
        or type(value.passed) is not bool
    ):
        raise ValueError("canonical selftest comparison has a foreign or incomplete record")
    result: dict[str, Any] = {"comparison_id": value.comparison_id, "passed": value.passed}
    for name in _FLOAT_FIELDS:
        result[name] = _require_finite_float(getattr(value, name), nonnegative=True)
    for name in _OPTIONAL_NONNEGATIVE_FLOAT_FIELDS:
        number = getattr(value, name)
        result[name] = None if number is None else _require_finite_float(number, nonnegative=True)
    for name in _OPTIONAL_COUNT_FIELDS:
        count = getattr(value, name)
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("canonical comparison counts must be nonnegative integers or null")
        result[name] = count
    result["failure_reason_ids"] = _strings(value.failure_reason_ids)
    result["elementwise_violation"] = _elementwise_violation(value.elementwise_violation)
    return result


def tolerance_result_json(value: ToleranceComparisonResult) -> bytes:
    """Encode the existing PROTOCOL closed result, never bless a partial/no-evidence comparison."""
    document: dict[str, Any]
    if type(value) is ComparisonNoEvidence:
        _require_status(value.status, ("no_evidence",))
        if (
            type(value.status) is not str
            or value.status != "no_evidence"
            or type(value.reason_id) is not str
            or not value.reason_id
        ):
            raise ValueError("canonical no-evidence status or reason is outside the wire variant")
        document = {
            "status": value.status,
            "reason_id": value.reason_id,
            "detail_ids": _strings(value.detail_ids),
        }
    elif type(value) is ToleranceComparisonVerdict:
        _require_status(value.status, ("pass", "fail"))
        if type(value.comparisons) is not tuple or not value.comparisons:
            raise ValueError("a numerical selftest verdict must contain every declared comparison")
        comparisons = [_diagnostic(item) for item in value.comparisons]
        identities = [item["comparison_id"] for item in comparisons]
        if len(set(identities)) != len(identities):
            raise ValueError("canonical comparisons repeat an observable identity")
        failures = _strings(value.exact_failure_reason_ids)
        passed = all(item["passed"] for item in comparisons) and not failures
        if (value.status == "pass") != passed:
            raise ValueError("canonical verdict status contradicts its retained per-role outcomes")
        document = {
            "status": value.status,
            "comparisons": comparisons,
            "exact_failure_reason_ids": failures,
        }
    else:
        raise TypeError("selftest serialization requires an exact canonical judge result")
    return rfc8785.dumps(document)
