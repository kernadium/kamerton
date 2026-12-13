"""Shared word tables and percentage/output-check formatters for forward and training rows."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, localcontext
from typing import Final

from kamerton_canonical.diagnostics.tolerance_resolution import UNRESOLVED_ENVELOPE_REASON

from ...jsonio import JsonObject, require_object
from ..distinct_examples import DISTINCT_EXAMPLE_COUNT
from .asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
    UNTRACED_BATCH_REASON,
)

MAX_DECIMAL_LENGTH: Final = 40
SMOKE_LIMIT_SHARE: Final = "0.1"
MAX_REPRESENTABLE_SHARE: Final = "100000000000000000000000000000000"
OUTPUT_CHECK_DISTINCT_EXAMPLES: Final = DISTINCT_EXAMPLE_COUNT
TOLERANCE_NO_EVIDENCE_PREFIX: Final = "tolerance_no_evidence:"
NOT_ASSESSED_AGAINST_TOL001: Final = "not_assessed_against_tol001"
ZERO_REFERENCE_MEDIAN_REASON: Final = "zero_reference_median"
REPEATABILITY_FULL_STATE: Final = "final_training_state"
REPEATABILITY_WEIGHTS_ONLY: Final = "trained_weights_only"
REPEATABILITY_FINAL_FORWARD_OUTPUT: Final = "final_forward_output"

TOLERANCE_REASON_DESCRIPTIONS: Mapping[str, str] = {
    BF16_NONDISCRIMINATING_REASON: "TOL-001 sets no tolerance at this network size in BF16",
    UNTRACED_BATCH_REASON: (
        "TOL-001 tolerance has not been derived at this batch size because that computation is "
        "too large"
    ),
    UNRESOLVED_ENVELOPE_REASON: (
        "TOL-001 gives no tolerance because no engine elementary-function envelope is admitted"
    ),
}
FAILED_OUTPUT_CHECK_REASONS: Mapping[str, str] = {
    "smoke_line_exceeded": "largest difference exceeded the 10% limit",
    "nonfinite_output": "non-finite output",
    "outside_derived_tolerance": "outside TOL-001 tolerance",
    "outside_derived_tolerance_no_smoke_threshold": "outside TOL-001 tolerance",
}
NOT_CHECKED_FORWARD_REASONS: Mapping[str, str] = {
    "did_not_run": "did not run",
    "no_reference_check_recorded": "no reference check was recorded",
    "no_reference_answer_for_this_plan": "no reference answer for this plan",
    "no_timed_session_output": "no timed forward-session output",
    "no_network_smoke_threshold": (
        "no 251-example network reference answer is stored for the 10% check"
    ),
    ZERO_REFERENCE_MEDIAN_REASON: (
        "the 251-example network reference answer has a zero median magnitude, "
        "so the 10% check cannot divide by it"
    ),
    "engine_weights_differ_from_reference_weights": (
        "engine weights differ from the reference weights"
    ),
    "reference_check_failed": "the reference check could not be completed",
    "tolerance_no_evidence": "TOL-001 gives no tolerance for this plan",
}

_HUNDRED: Final = Decimal(100)
_PLAIN_PERCENT_CAP: Final = Decimal(1_000_000)
_WIDE_DECIMAL_PREC: Final = 80


def format_percent(
    ratio: Decimal, *, threshold: Decimal | None = None, lower_bound: bool = False
) -> str:
    """Format a nonnegative ratio as plain percentage text without hiding threshold crossings."""
    with localcontext() as ctx:
        ctx.prec = _WIDE_DECIMAL_PREC
        pct = ratio * _HUNDRED
        if lower_bound or pct >= _PLAIN_PERCENT_CAP:
            return "more than 1,000,000%"
        if pct == 0:
            return "0.0%"
        if pct < Decimal("0.1"):
            return "<0.1%"
        rounded = pct.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        if threshold is not None:
            limit_pct = threshold * _HUNDRED
            if ratio > threshold and rounded <= limit_pct:
                return f"{pct.quantize(Decimal('0.01'), rounding=ROUND_CEILING)}%"
            if ratio < threshold and rounded >= limit_pct:
                return f"{pct.quantize(Decimal('0.01'), rounding=ROUND_FLOOR)}%"
        return f"{rounded}%"


def format_limit_percent(limit: Decimal | str) -> str:
    """Format a threshold fraction (such as 0.1) concisely (such as 10%)."""
    return format((Decimal(limit) * _HUNDRED).normalize(), "f") + "%"


def reference_reason_words(reason: str) -> str:
    """Plain words for any reference-check reason code from the single shared word tables."""
    if reason.startswith(TOLERANCE_NO_EVIDENCE_PREFIX):
        suffix = reason.removeprefix(TOLERANCE_NO_EVIDENCE_PREFIX)
        return TOLERANCE_REASON_DESCRIPTIONS.get(suffix, suffix.replace("_", " "))
    if reason in FAILED_OUTPUT_CHECK_REASONS:
        return FAILED_OUTPUT_CHECK_REASONS[reason]
    if reason in NOT_CHECKED_FORWARD_REASONS:
        return NOT_CHECKED_FORWARD_REASONS[reason]
    return reason.replace("_", " ")


def _format_training_output_check(check: JsonObject) -> str:
    base = "Training output was not compared with a numerical reference."
    raw_rep = check.get("repeatability")
    if raw_rep is None:
        return base
    rep = require_object(raw_rep, "output check repeatability")
    status = rep["status"]
    if status == "not_assessed":
        if rep["scope"] == REPEATABILITY_WEIGHTS_ONLY:
            return (
                f"{base} Repeatability of final trained weights was not assessed "
                "(fewer than 2 comparable starts; optimizer state was not compared)."
            )
        return (
            f"{base} Repeatability of final training state was not assessed "
            "(fewer than 2 comparable starts)."
        )
    count = int(str(rep["repeat_count"]))
    verb = "matched" if status == "matched" else "differed"
    if rep["scope"] == REPEATABILITY_WEIGHTS_ONLY:
        return (
            f"{base} Final trained weights {verb} across {count} repeats; "
            "optimizer state was not compared."
        )
    return f"{base} Final training state {verb} across {count} repeats."


def _tolerance_sentence(status: object, tol_text: str | None) -> str | None:
    if status == "passed":
        return "Derived TOL-001 comparison: passed."
    if status == "failed":
        return "Derived TOL-001 comparison: outside tolerance."
    if status == "no_evidence" and tol_text is not None:
        return f"{tol_text}."
    return None


def _format_passed_forward_check(check: JsonObject, tol_text: str | None) -> str:
    tol_status = check.get("tolerance_status")
    raw_share = check.get("largest_difference_share_of_median")
    raw_limit = check.get("limit_share_of_median")
    if not (isinstance(raw_share, str) and isinstance(raw_limit, str)):
        raise ValueError("passed output check requires explicit 10% comparison metrics")
    limit = Decimal(raw_limit)
    diff_pct = format_percent(Decimal(raw_share), threshold=limit)
    limit_pct = format_limit_percent(limit)
    tol_sentence = _tolerance_sentence(tol_status, tol_text)
    if tol_status not in {"passed", "no_evidence"} or tol_sentence is None:
        raise ValueError("passed output check requires explicit verified tolerance status")
    return (
        f"Output check passed: largest difference from the reference {diff_pct} of the "
        f"median reference output (limit {limit_pct}); retained final forward outputs of "
        f"checked sessions. {tol_sentence}"
    )


def _format_smoke_exceeded_check(check: JsonObject, tol_text: str | None) -> str:
    limit = Decimal(str(check["limit_share_of_median"]))
    diff_pct = format_percent(
        Decimal(str(check["largest_difference_share_of_median"])),
        threshold=limit,
        lower_bound=bool(check.get("difference_share_lower_bound")),
    )
    limit_pct = format_limit_percent(limit)
    reason_words = FAILED_OUTPUT_CHECK_REASONS["smoke_line_exceeded"]
    base = (
        f"Output check failed: {reason_words} "
        f"({diff_pct} of the median reference output; limit {limit_pct})."
    )
    tol_sentence = _tolerance_sentence(check.get("tolerance_status"), tol_text)
    return f"{base} {tol_sentence}" if tol_sentence is not None else base


def _format_outside_tolerance_check(check: JsonObject) -> str:
    reason_words = FAILED_OUTPUT_CHECK_REASONS["outside_derived_tolerance"]
    base = f"Output check failed: {reason_words}."
    raw_share = check.get("largest_difference_share_of_median")
    raw_limit = check.get("limit_share_of_median")
    if not (isinstance(raw_share, str) and isinstance(raw_limit, str)):
        return base
    share, limit = Decimal(raw_share), Decimal(raw_limit)
    lower_bound = bool(check.get("difference_share_lower_bound"))
    diff_pct = format_percent(share, threshold=limit, lower_bound=lower_bound)
    limit_pct = format_limit_percent(limit)
    if not lower_bound and share <= limit:
        return (
            f"{base} Within the {limit_pct} line: largest difference {diff_pct} of the "
            f"median reference output (limit {limit_pct})."
        )
    return (
        f"{base} Largest difference {diff_pct} of the median reference output (limit {limit_pct})."
    )


def _format_failed_forward_check(check: JsonObject, tol_text: str | None) -> str:
    reason = str(check["reason_code"])
    if reason == "smoke_line_exceeded":
        return _format_smoke_exceeded_check(check, tol_text)
    if reason == "nonfinite_output":
        return f"Output check failed: {FAILED_OUTPUT_CHECK_REASONS[reason]}."
    if reason == "outside_derived_tolerance":
        return _format_outside_tolerance_check(check)
    if reason == "outside_derived_tolerance_no_smoke_threshold":
        return (
            f"Output check failed: {FAILED_OUTPUT_CHECK_REASONS[reason]}. "
            f"10% check not run: {NOT_CHECKED_FORWARD_REASONS['no_network_smoke_threshold']}."
        )
    raise ValueError("unknown failed output check reason")


def _format_not_checked_forward_check(check: JsonObject, tol_text: str | None) -> str:
    reason = str(check["reason_code"])
    if reason == "tolerance_no_evidence" and tol_text is not None:
        return f"Output not checked: {tol_text}."
    plain = NOT_CHECKED_FORWARD_REASONS[reason]
    tol_sentence = _tolerance_sentence(check.get("tolerance_status"), tol_text)
    if tol_sentence is not None:
        return f"Output not checked: {plain}. {tol_sentence}"
    return f"Output not checked: {plain}."


def _forward_repeatability_sentence(check: JsonObject) -> str | None:
    raw_rep = check.get("repeatability")
    if raw_rep is None:
        return None
    rep = require_object(raw_rep, "output check repeatability")
    if rep["status"] != "mismatched":
        raise ValueError("forward output check repeatability supports mismatched records only")
    count = int(str(rep["repeat_count"]))
    return f"Final forward outputs differed across {count} repeats."


def format_output_check(check: JsonObject, *, operation: str) -> str:
    """Format a validated public output_check object into plain reader text."""
    if operation == "ordinary_train_session_completed_work_v1":
        return _format_training_output_check(check)
    outcome = str(check["outcome"])
    raw_tol = check.get("tolerance_reason")
    tol_text = TOLERANCE_REASON_DESCRIPTIONS[str(raw_tol)] if isinstance(raw_tol, str) else None
    if outcome == "passed":
        base = _format_passed_forward_check(check, tol_text)
    elif outcome == "failed":
        base = _format_failed_forward_check(check, tol_text)
    elif outcome == "not_checked":
        base = _format_not_checked_forward_check(check, tol_text)
    else:
        raise ValueError("unknown public output check outcome")
    rep_sentence = _forward_repeatability_sentence(check)
    return f"{base} {rep_sentence}" if rep_sentence is not None else base


__all__ = [
    "FAILED_OUTPUT_CHECK_REASONS",
    "MAX_DECIMAL_LENGTH",
    "MAX_REPRESENTABLE_SHARE",
    "NOT_ASSESSED_AGAINST_TOL001",
    "NOT_CHECKED_FORWARD_REASONS",
    "OUTPUT_CHECK_DISTINCT_EXAMPLES",
    "REPEATABILITY_FINAL_FORWARD_OUTPUT",
    "REPEATABILITY_FULL_STATE",
    "REPEATABILITY_WEIGHTS_ONLY",
    "SMOKE_LIMIT_SHARE",
    "TOLERANCE_NO_EVIDENCE_PREFIX",
    "TOLERANCE_REASON_DESCRIPTIONS",
    "ZERO_REFERENCE_MEDIAN_REASON",
    "format_limit_percent",
    "format_output_check",
    "format_percent",
    "reference_reason_words",
]
