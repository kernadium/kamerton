"""Tolerance formula constants read fail-closed from spec/decisions/TOL-001.json."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

from .number_formats import FLOATS
from .spec_views import load_json_object, require_object, require_string

_TOLERANCE_SPEC_PATH = "spec/decisions/TOL-001.json"
_BASELINE_AGREEMENT_PATTERN = re.compile(r"RMS\(H1-H2\)<=([0-9.eE+-]+)\*RMS\(H1\)")
_MARGIN_FRACTION_PATTERN = re.compile(r"\bm=([0-9.]+)\*d\b")
_MARGIN_FACTOR_PATTERN = re.compile(r"\bL=max\(([0-9.]+)\*d,F_dtype\)")
_RELATIVE_FLOOR_PATTERN = re.compile(
    r"Use ([0-9.eE+-]+) for FP32 stored roles and ([0-9.eE+-]+) for BF16 stored roles"
)
_ELEMENTWISE_MARGIN_PATTERN = re.compile(r"\bL_inf=max\(([0-9.]+)\*E_inf,elem_floor\)")
_ELEMENTWISE_FLOOR_PATTERN = re.compile(
    r"elem_floor=([0-9.eE+-]+)\*max\|H\| \(FP32\) or ([0-9.]+)\*ULP_bf16\(max\|H\|\) \(BF16\)"
)
_SUBNORMAL_EXPONENT_PATTERN = re.compile(r"0<abs\(H\[i\]\)<2\^([-+]?\d+)")
_LEGAL_VARIANT_SET_PATTERN = re.compile(r"\bV=\{([A-Za-z0-9_,]+)\}")


def tolerance_input_paths(root: Path) -> tuple[Path, ...]:
    """Return the tolerance decision file consumed by tolerance_facts."""
    return (root / _TOLERANCE_SPEC_PATH,)


def _extract_groups(
    pattern: re.Pattern[str], text: str, expected_count: int, field_label: str
) -> tuple[str, ...]:
    match = pattern.search(text)
    if match is None or len(match.groups()) != expected_count:
        raise ValueError(f"{_TOLERANCE_SPEC_PATH} is missing expected {field_label} expression")
    return tuple(match.group(index) for index in range(1, expected_count + 1))


def _fp32_smallest_normal_exponent() -> int:
    for number_format in FLOATS:
        if number_format.key == "fp32":
            return 1 - number_format.bias
    raise ValueError("number_formats.FLOATS does not define fp32")


def _legal_variant_count(inputs_text: str, legal_variants: dict[str, object]) -> int:
    (variant_csv,) = _extract_groups(
        _LEGAL_VARIANT_SET_PATTERN, inputs_text, 1, "preregistered legal variant set"
    )
    variant_ids = [part.strip() for part in variant_csv.split(",") if part.strip()]
    if not variant_ids or len(set(variant_ids)) != len(variant_ids):
        raise ValueError(f"{_TOLERANCE_SPEC_PATH} legal variant set V={{...}} is empty or repeated")
    for variant_id in variant_ids:
        require_string(legal_variants, variant_id, f"{_TOLERANCE_SPEC_PATH} legal_variants")
    return len(variant_ids)


def tolerance_facts(root: Path) -> dict[str, object]:
    """Derive TOL-001 numeric formula constants fail-closed from spec/decisions/TOL-001.json."""
    document = load_json_object(root / _TOLERANCE_SPEC_PATH)
    normative = require_object(document, "normative_value", _TOLERANCE_SPEC_PATH)
    baseline = require_object(normative, "baseline", f"{_TOLERANCE_SPEC_PATH} normative_value")
    comparison = require_object(normative, "comparison", f"{_TOLERANCE_SPEC_PATH} normative_value")
    legal_variants = require_object(
        normative, "legal_variants", f"{_TOLERANCE_SPEC_PATH} normative_value"
    )
    agreement_text = require_string(baseline, "agreement", f"{_TOLERANCE_SPEC_PATH} baseline")
    formula_text = require_string(comparison, "formula", f"{_TOLERANCE_SPEC_PATH} comparison")
    inputs_text = require_string(comparison, "inputs", f"{_TOLERANCE_SPEC_PATH} comparison")
    legal_variant_count = _legal_variant_count(inputs_text, legal_variants)

    (baseline_agreement_relative,) = _extract_groups(
        _BASELINE_AGREEMENT_PATTERN, agreement_text, 1, "baseline agreement criterion"
    )
    (margin_fraction,) = _extract_groups(
        _MARGIN_FRACTION_PATTERN, formula_text, 1, "normwise margin fraction"
    )
    (margin_factor,) = _extract_groups(
        _MARGIN_FACTOR_PATTERN, formula_text, 1, "normwise margin factor"
    )
    fp32_relative_floor, bf16_relative_floor = _extract_groups(
        _RELATIVE_FLOOR_PATTERN, formula_text, 2, "actual-storage relative floors"
    )
    (elementwise_margin_factor,) = _extract_groups(
        _ELEMENTWISE_MARGIN_PATTERN, formula_text, 1, "elementwise margin factor"
    )
    fp32_elementwise_floor, bf16_elementwise_ulp_factor = _extract_groups(
        _ELEMENTWISE_FLOOR_PATTERN, formula_text, 2, "elementwise floors"
    )
    (subnormal_bound_exponent,) = _extract_groups(
        _SUBNORMAL_EXPONENT_PATTERN, formula_text, 1, "subnormal magnitude bound"
    )

    if Decimal(margin_factor) != Decimal("1") + Decimal(margin_fraction):
        raise ValueError(
            f"{_TOLERANCE_SPEC_PATH} margin factor ({margin_factor}) "
            f"does not equal 1 + {margin_fraction}"
        )
    if Decimal(elementwise_margin_factor) != Decimal(margin_factor):
        raise ValueError(
            f"{_TOLERANCE_SPEC_PATH} elementwise margin factor ({elementwise_margin_factor}) "
            f"does not match normwise margin factor ({margin_factor})"
        )
    expected_subnormal_exponent = _fp32_smallest_normal_exponent()
    if int(subnormal_bound_exponent) != expected_subnormal_exponent:
        raise ValueError(
            f"{_TOLERANCE_SPEC_PATH} subnormal exponent ({subnormal_bound_exponent}) "
            f"does not match IEEE binary32 minimum normal exponent ({expected_subnormal_exponent})"
        )

    return {
        "legal_variant_count": legal_variant_count,
        "baseline_agreement_relative": baseline_agreement_relative,
        "margin_fraction": margin_fraction,
        "margin_factor": margin_factor,
        "fp32_relative_floor": fp32_relative_floor,
        "bf16_relative_floor": bf16_relative_floor,
        "elementwise_margin_factor": elementwise_margin_factor,
        "fp32_elementwise_floor": fp32_elementwise_floor,
        "bf16_elementwise_ulp_factor": bf16_elementwise_ulp_factor,
        "subnormal_bound_exponent": subnormal_bound_exponent,
    }
