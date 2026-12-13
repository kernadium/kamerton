"""Single authoritative judge for the 10% reference line and separate TOL-001 verdicts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, localcontext
from typing import Final

from ...jsonio import BenchmarkError, JsonObject, JsonValue, require_object, require_string
from ...statistics import decimal_text
from .asset_refusal import smoke_only_tolerances
from .words import (
    MAX_DECIMAL_LENGTH,
    MAX_REPRESENTABLE_SHARE,
    NOT_ASSESSED_AGAINST_TOL001,
    OUTPUT_CHECK_DISTINCT_EXAMPLES,
    SMOKE_LIMIT_SHARE,
    TOLERANCE_NO_EVIDENCE_PREFIX,
    ZERO_REFERENCE_MEDIAN_REASON,
)

_LARGE_SHARE_CUTOFF: Final = Decimal("1e20")
_MAX_SHARE_DECIMAL: Final = Decimal(MAX_REPRESENTABLE_SHARE)
_TINY_SHARE_FLOOR: Final = Decimal("1e-24")
_WIDE_DECIMAL_PREC: Final = 80
_SIGNIFICANT_DIGITS: Final = 15


@dataclass(frozen=True, slots=True)
class SmokePolicy:
    """Reference median and whether the 10% line decides the benchmark verdict."""

    reference_median: float | None = None
    benchmark_verdict: bool = False


@dataclass(frozen=True, slots=True)
class DifferenceShare:
    """Single computed 10% line ratio, median, and threshold verdict."""

    reference_median_magnitude: str
    largest_difference_share_of_median: str
    limit_share_of_median: str
    difference_share_lower_bound: bool
    distinct_example_count: int
    exceeded: bool

    def as_dict(self) -> JsonObject:
        return {
            "reference_median_magnitude": self.reference_median_magnitude,
            "largest_difference_share_of_median": self.largest_difference_share_of_median,
            "limit_share_of_median": self.limit_share_of_median,
            "difference_share_lower_bound": self.difference_share_lower_bound,
            "distinct_example_count": self.distinct_example_count,
            "exceeded": self.exceeded,
        }


def _bounded_positive_decimal(value: float) -> str:
    exact = Decimal(repr(value))
    rendered = decimal_text(exact)
    if len(rendered) <= MAX_DECIMAL_LENGTH:
        return rendered
    with localcontext() as ctx:
        ctx.prec = _SIGNIFICANT_DIGITS
        ctx.rounding = ROUND_HALF_UP
        rounded = +exact
    rendered = decimal_text(rounded)
    if len(rendered) > MAX_DECIMAL_LENGTH:
        rendered = decimal_text(rounded.quantize(_TINY_SHARE_FLOOR, rounding=ROUND_HALF_UP))
    return rendered


def validated_maximum_difference(comparisons: Sequence[JsonObject]) -> float:
    """Validate every comparison's maximum_absolute_difference before taking the maximum."""
    if not comparisons:
        return 0.0
    values: list[float] = []
    for item in comparisons:
        diffs = require_object(item.get("differences"), "differences")
        raw = diffs.get("maximum_absolute_difference")
        if raw is None or isinstance(raw, bool):
            raise BenchmarkError(
                "BENCH_REFERENCE_CHECK", "comparison lacks maximum_absolute_difference"
            )
        try:
            numeric = float(str(raw))
        except ValueError as error:
            raise BenchmarkError(
                "BENCH_REFERENCE_CHECK", "maximum_absolute_difference must be numeric"
            ) from error
        if not math.isfinite(numeric) or numeric < 0.0:
            raise BenchmarkError(
                "BENCH_REFERENCE_CHECK",
                "maximum_absolute_difference must be finite and nonnegative",
            )
        values.append(numeric)
    return max(values)


def evaluate_reference_line(max_abs_diff: float, median_magnitude: float) -> DifferenceShare:
    """Compute exact 80-digit Decimal share against the 10% line once."""
    if not math.isfinite(max_abs_diff) or max_abs_diff < 0.0 or not math.isfinite(median_magnitude):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "output check magnitudes must be finite")
    if median_magnitude <= 0.0:
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "reference median magnitude must be positive")
    limit = Decimal(SMOKE_LIMIT_SHARE)
    with localcontext() as ctx:
        ctx.prec = _WIDE_DECIMAL_PREC
        exact_share = Decimal(repr(max_abs_diff)) / Decimal(repr(median_magnitude))
        exceeded = exact_share > limit
        share_text, is_lower_bound = _format_share(exact_share, limit=limit, exceeded=exceeded)
    return DifferenceShare(
        reference_median_magnitude=_bounded_positive_decimal(median_magnitude),
        largest_difference_share_of_median=share_text,
        limit_share_of_median=SMOKE_LIMIT_SHARE,
        difference_share_lower_bound=is_lower_bound,
        distinct_example_count=OUTPUT_CHECK_DISTINCT_EXAMPLES,
        exceeded=exceeded,
    )


def _format_share(exact_share: Decimal, *, limit: Decimal, exceeded: bool) -> tuple[str, bool]:
    if exact_share == 0:
        return "0", False
    if exact_share > _MAX_SHARE_DECIMAL:
        return MAX_REPRESENTABLE_SHARE, True
    rounding = ROUND_CEILING if exceeded else ROUND_HALF_UP
    if exact_share >= _LARGE_SHARE_CUTOFF:
        bounded = exact_share.quantize(Decimal("1"), rounding=rounding)
    elif exact_share < _TINY_SHARE_FLOOR:
        bounded = _TINY_SHARE_FLOOR
    else:
        with localcontext() as sig_ctx:
            sig_ctx.prec = _SIGNIFICANT_DIGITS
            sig_ctx.rounding = rounding
            bounded = +exact_share
        if exceeded and bounded <= limit:
            bounded = exact_share.quantize(Decimal("1e-18"), rounding=ROUND_CEILING)
    rendered = decimal_text(bounded)
    if len(rendered) > MAX_DECIMAL_LENGTH:
        rendered = decimal_text(bounded.quantize(_TINY_SHARE_FLOOR, rounding=rounding))
    return rendered, False


def tolerance_verdict(tolerances: Sequence[JsonObject]) -> tuple[str | None, str | None]:
    """Derive one separate TOL-001 status and no-evidence reason from comparison records."""
    if not tolerances:
        return None, None
    statuses: set[str] = set()
    no_evidence_reasons: set[str] = set()
    for tol in tolerances:
        status = require_string(tol.get("status"), "tolerance status")
        if status == "derived":
            passed = tol.get("passed")
            if type(passed) is not bool:
                raise BenchmarkError(
                    "BENCH_REFERENCE_CHECK", "derived tolerance comparison requires boolean passed"
                )
            statuses.add("passed" if passed else "failed")
        elif status == "no_evidence":
            reason_id = require_string(tol.get("reason_id"), "tolerance reason id")
            statuses.add("no_evidence")
            no_evidence_reasons.add(reason_id)
        else:
            raise BenchmarkError("BENCH_REFERENCE_CHECK", f"unsupported tolerance status: {status}")
    if "failed" in statuses:
        return "failed", None
    if len(no_evidence_reasons) > 1:
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "conflicting tolerance reasons in check")
    if no_evidence_reasons:
        return "no_evidence", next(iter(no_evidence_reasons))
    return ("passed", None) if "passed" in statuses else (None, None)


def _all_no_evidence(tolerances: list[JsonObject]) -> bool:
    return bool(tolerances) and all(tol.get("status") == "no_evidence" for tol in tolerances)


def _benchmark_status(outcome: str, policy: SmokePolicy) -> str | None:
    if not policy.benchmark_verdict:
        return None
    if outcome == "within_tolerance":
        return "verified"
    if outcome == "outside_tolerance":
        return "failed"
    return "not_verified"


def _failed_reason(line: DifferenceShare | None, missing_line_reason: str) -> str:
    if line is not None and line.exceeded:
        return "smoke_line_exceeded"
    if line is None and missing_line_reason == "no_network_smoke_threshold":
        return "outside_derived_tolerance_no_smoke_threshold"
    return "outside_derived_tolerance"


def _no_evidence_outcome(
    tolerances: list[JsonObject],
    tol_reason: str | None,
    line: DifferenceShare | None,
    missing_line_reason: str,
    policy: SmokePolicy,
) -> tuple[str, str | None, str | None]:
    all_no_evidence = _all_no_evidence(tolerances)
    if all_no_evidence and line is not None:
        return (
            "within_tolerance",
            NOT_ASSESSED_AGAINST_TOL001,
            _benchmark_status("within_tolerance", policy),
        )
    if all_no_evidence and (
        smoke_only_tolerances(tolerances) or missing_line_reason == ZERO_REFERENCE_MEDIAN_REASON
    ):
        return "not_assessed", missing_line_reason, _benchmark_status("not_assessed", policy)
    if tol_reason is not None:
        return (
            "not_assessed",
            f"{TOLERANCE_NO_EVIDENCE_PREFIX}{tol_reason}",
            _benchmark_status("not_assessed", policy),
        )
    return (
        "outside_tolerance",
        "outside_derived_tolerance",
        _benchmark_status("outside_tolerance", policy),
    )


def _decide_outcome(
    *,
    tolerances: list[JsonObject],
    tol_summary: tuple[str | None, str | None],
    line_result: tuple[DifferenceShare | None, str],
    policy: SmokePolicy,
) -> tuple[str, str | None, str | None]:
    tol_status, tol_reason = tol_summary
    line, missing_line_reason = line_result
    if tol_status == "failed" or (line is not None and line.exceeded):
        return (
            "outside_tolerance",
            _failed_reason(line, missing_line_reason),
            _benchmark_status("outside_tolerance", policy),
        )
    if tol_status == "no_evidence":
        return _no_evidence_outcome(tolerances, tol_reason, line, missing_line_reason, policy)
    if tol_status == "passed":
        if line is None and policy.benchmark_verdict:
            return "not_assessed", missing_line_reason, _benchmark_status("not_assessed", policy)
        return (
            "within_tolerance",
            missing_line_reason if line is None else None,
            _benchmark_status("within_tolerance", policy),
        )
    return (
        "outside_tolerance",
        "outside_derived_tolerance",
        _benchmark_status("outside_tolerance", policy),
    )


def _resolve_reference_line(
    comparisons: list[JsonObject], max_diff: float, reference_median: float | None
) -> tuple[DifferenceShare | None, str]:
    if reference_median is None:
        return None, "no_network_smoke_threshold"
    if not math.isfinite(reference_median) or reference_median < 0.0:
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "output check magnitudes must be finite")
    if reference_median == 0.0:
        return None, ZERO_REFERENCE_MEDIAN_REASON
    if not comparisons:
        return None, "no_network_smoke_threshold"
    return evaluate_reference_line(max_diff, reference_median), "no_network_smoke_threshold"


def evaluate_check_outcome(comparisons: list[JsonObject], policy: SmokePolicy) -> JsonObject:
    """Compute the single record's outcome, separate tolerance verdict, and 10% share once."""
    diffs = [require_object(row["differences"], "differences") for row in comparisons]
    max_diff = validated_maximum_difference(comparisons)
    tolerances = [require_object(row["tolerance"], "tolerance") for row in comparisons]
    tol_summary = tolerance_verdict(tolerances)
    line_result = _resolve_reference_line(comparisons, max_diff, policy.reference_median)
    outcome, reason, status = _decide_outcome(
        tolerances=tolerances,
        tol_summary=tol_summary,
        line_result=line_result,
        policy=policy,
    )
    tol_status, tol_reason = tol_summary
    line, _missing_line_reason = line_result
    record: JsonObject = {
        "compared_value_count": sum(int(str(diff["element_count"])) for diff in diffs),
        "comparisons": list[JsonValue](comparisons),
        "outcome": outcome,
        "reason": reason,
        "tolerance_status": tol_status,
        "tolerance_reason": tol_reason,
        "reference_line": None if line is None else line.as_dict(),
    }
    if status is not None:
        record["status"] = status
    return record


__all__ = [
    "DifferenceShare",
    "SmokePolicy",
    "evaluate_check_outcome",
    "evaluate_reference_line",
    "tolerance_verdict",
    "validated_maximum_difference",
]
