"""Closed output-check schema and fail-closed validation for public benchmark result rows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from ...comparison.identity import PYTORCH_ENGINE_ID
from ...comparison.trained_weights import TRAINED_WEIGHTS_LABEL
from ...forward_session.reference.words import (
    FAILED_OUTPUT_CHECK_REASONS,
    MAX_DECIMAL_LENGTH,
    MAX_REPRESENTABLE_SHARE,
    NOT_CHECKED_FORWARD_REASONS,
    OUTPUT_CHECK_DISTINCT_EXAMPLES,
    REPEATABILITY_FINAL_FORWARD_OUTPUT,
    REPEATABILITY_FULL_STATE,
    REPEATABILITY_WEIGHTS_ONLY,
    SMOKE_LIMIT_SHARE,
    TOLERANCE_REASON_DESCRIPTIONS,
    ZERO_REFERENCE_MEDIAN_REASON,
)
from ...jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_exact_fields,
    require_object,
    require_string,
)
from .routes import PublicResultRoute

MIN_REPEATABILITY_STARTS = 2
MAX_PUBLIC_REPEAT_COUNT = 100_000
TRAINING_LABEL = TRAINED_WEIGHTS_LABEL
PYTORCH_ENGINE_IDS = frozenset({PYTORCH_ENGINE_ID})

OUTPUT_CHECK_FIELDS = frozenset(
    {
        "outcome",
        "scope",
        "reason_code",
        "largest_difference_share_of_median",
        "limit_share_of_median",
        "difference_share_lower_bound",
        "tolerance_status",
        "tolerance_reason",
        "distinct_example_count",
        "repeatability",
    }
)
OUTPUT_CHECK_OUTCOMES = frozenset({"passed", "failed", "not_checked"})
TOLERANCE_STATUSES = frozenset({"passed", "failed", "no_evidence"})
FORWARD_OUTPUT_CHECK_SCOPE = "retained_final_forward_outputs_of_checked_sessions"
TRAINING_OUTPUT_CHECK_SCOPE = "training_not_compared_with_reference"
TRAINING_NOT_CHECKED_REASON = "training_not_compared_with_reference"

REPEATABILITY_FIELDS = frozenset({"status", "scope", "repeat_count"})
REPEATABILITY_DECLARED_FIELDS = REPEATABILITY_FIELDS | {"declared_repeatable"}
REPEATABILITY_STATUSES = frozenset({"matched", "mismatched", "not_assessed"})

_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z", re.ASCII)


def parse_bounded_decimal(value: JsonValue, label: str, *, strictly_positive: bool) -> Decimal:
    """Validate bounded non-scientific decimal text and return its parsed Decimal value."""
    text = require_string(value, label)
    if len(text) > MAX_DECIMAL_LENGTH or _DECIMAL.fullmatch(text) is None:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"{label} must be bounded decimal text")
    try:
        parsed = Decimal(text)
    except InvalidOperation as error:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"{label} must be decimal text") from error
    if (parsed <= 0) if strictly_positive else (parsed < 0):
        bound = "positive" if strictly_positive else "nonnegative"
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"{label} must be {bound}")
    return parsed


@dataclass(frozen=True, slots=True)
class SmokeMetrics:
    """Paired difference share, 10% limit, and 251-example basis for a forward output check."""

    largest_difference_share_of_median: str
    limit_share_of_median: str
    distinct_example_count: int
    difference_share_lower_bound: bool


def forward_output_check(
    *,
    outcome: str,
    tolerance_status: str | None,
    reason_code: str | None = None,
    metrics: SmokeMetrics | None = None,
    tolerance_reason: str | None = None,
) -> JsonObject:
    """Construct a closed forward output_check object without inferring verdicts."""
    return {
        "outcome": outcome,
        "scope": FORWARD_OUTPUT_CHECK_SCOPE,
        "reason_code": reason_code,
        "largest_difference_share_of_median": (
            None if metrics is None else metrics.largest_difference_share_of_median
        ),
        "limit_share_of_median": None if metrics is None else metrics.limit_share_of_median,
        "difference_share_lower_bound": (
            False if metrics is None else metrics.difference_share_lower_bound
        ),
        "tolerance_status": tolerance_status,
        "tolerance_reason": tolerance_reason,
        "distinct_example_count": None if metrics is None else metrics.distinct_example_count,
        "repeatability": None,
    }


def forward_repeatability_from_report(
    report: JsonObject | None, *, declared_repeatable: bool
) -> JsonObject | None:
    """Extract a mismatched forward repeatability record from verified repeatability cohorts."""
    rep = report.get("repeatability") if isinstance(report, dict) else None
    cohorts = rep.get("cohorts") if isinstance(rep, dict) else None
    if (
        not isinstance(rep, dict)
        or rep.get("status") != "mismatched"
        or not isinstance(cohorts, list)
    ):
        return None
    comparable = 0
    has_mismatch = False
    for entry in cohorts:
        ids = entry.get("execution_ids") if isinstance(entry, dict) else None
        if not isinstance(entry, dict) or not isinstance(ids, list):
            return None
        if len(ids) >= MIN_REPEATABILITY_STARTS:
            comparable += len(ids)
            has_mismatch = has_mismatch or entry.get("status") == "mismatched"
    if not has_mismatch or comparable < MIN_REPEATABILITY_STARTS:
        return None
    record: JsonObject = {
        "status": "mismatched",
        "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT,
        "repeat_count": comparable,
    }
    if declared_repeatable:
        record["declared_repeatable"] = True
    return record


def training_output_check(*, repeatability: JsonObject | None = None) -> JsonObject:
    """Construct a closed training output_check object."""
    return {
        "outcome": "not_checked",
        "scope": TRAINING_OUTPUT_CHECK_SCOPE,
        "reason_code": TRAINING_NOT_CHECKED_REASON,
        "largest_difference_share_of_median": None,
        "limit_share_of_median": None,
        "difference_share_lower_bound": False,
        "tolerance_status": None,
        "tolerance_reason": None,
        "distinct_example_count": None,
        "repeatability": repeatability,
    }


def _validate_repeatability(
    repeatability: JsonObject, row: JsonObject, *, expected_scope: str, label: str
) -> None:
    expected_fields = (
        REPEATABILITY_DECLARED_FIELDS
        if "declared_repeatable" in repeatability
        else REPEATABILITY_FIELDS
    )
    require_exact_fields(repeatability, expected_fields, "output check repeatability")
    status = repeatability["status"]
    if status not in REPEATABILITY_STATUSES:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"unknown {label} repeatability status")
    if "declared_repeatable" in repeatability and repeatability["declared_repeatable"] is not True:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "declared_repeatable may be set only to true on a mismatched repeatability record",
        )
    if "declared_repeatable" in repeatability and status != "mismatched":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "declared_repeatable is permitted only when repeatability status is mismatched",
        )
    if repeatability["scope"] != expected_scope:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", f"{label} repeatability scope differs from route"
        )
    count = repeatability["repeat_count"]
    if status == "not_assessed":
        if type(count) is not int or not 0 <= count < MIN_REPEATABILITY_STARTS:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                f"not_assessed {label} repeatability repeat_count must be below 2",
            )
    elif type(count) is not int or not MIN_REPEATABILITY_STARTS <= count <= MAX_PUBLIC_REPEAT_COUNT:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", f"{label} repeatability repeat_count must be at least 2"
        )
    if row["outcome"] == "preview":
        measurements = require_object(row["measurements"], "public measurements")
        measured_repeats = int(str(measurements["repeat_count"]))
        if count > measured_repeats:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                f"{label} repeatability repeat_count exceeds measured repeat_count",
            )


def _validate_training_repeatability(
    repeatability: JsonObject, row: JsonObject, route: PublicResultRoute
) -> None:
    expected_scope = (
        REPEATABILITY_WEIGHTS_ONLY
        if route.engine_id in PYTORCH_ENGINE_IDS
        else REPEATABILITY_FULL_STATE
    )
    _validate_repeatability(repeatability, row, expected_scope=expected_scope, label="training")


def _validate_training_output_check(
    check: JsonObject, row: JsonObject, route: PublicResultRoute
) -> None:
    if check["scope"] != TRAINING_OUTPUT_CHECK_SCOPE:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "training output check scope is invalid")
    if check["outcome"] != "not_checked" or check["reason_code"] != TRAINING_NOT_CHECKED_REASON:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training output check must stay not_checked with training_not_compared_with_reference",
        )
    if check["difference_share_lower_bound"] is not False or any(
        check[field] is not None
        for field in (
            "largest_difference_share_of_median",
            "limit_share_of_median",
            "tolerance_status",
            "tolerance_reason",
            "distinct_example_count",
        )
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "training output check cannot carry forward comparison metrics"
        )
    raw_rep = check["repeatability"]
    if raw_rep is None:
        return
    if row["outcome"] == "did_not_run":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "did_not_run training row cannot carry repeatability evidence"
        )
    _validate_training_repeatability(
        require_object(raw_rep, "output check repeatability"), row, route
    )


def _validate_smoke_metrics(
    check: JsonObject, *, required: bool, allow_lower_bound: bool
) -> tuple[Decimal, Decimal] | None:
    lower_bound = check["difference_share_lower_bound"]
    if type(lower_bound) is not bool:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "difference_share_lower_bound must be a boolean"
        )
    share_raw = check["largest_difference_share_of_median"]
    limit_raw = check["limit_share_of_median"]
    count_raw = check["distinct_example_count"]
    present = [item is not None for item in (share_raw, limit_raw, count_raw)]
    if not any(present):
        if required:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "output check metrics are required for this outcome"
            )
        if lower_bound:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "difference_share_lower_bound requires comparison metrics"
            )
        return None
    if not all(present):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "output check share, limit, and example count must pair together"
        )
    share = parse_bounded_decimal(
        share_raw, "output check difference share", strictly_positive=False
    )
    limit = parse_bounded_decimal(limit_raw, "output check limit share", strictly_positive=True)
    if limit_raw != SMOKE_LIMIT_SHARE:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "output check limit share must be 0.1")
    if type(count_raw) is not int or count_raw != OUTPUT_CHECK_DISTINCT_EXAMPLES:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "output check distinct_example_count must be 251"
        )
    if lower_bound and (not allow_lower_bound or share_raw != MAX_REPRESENTABLE_SHARE):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "difference_share_lower_bound requires a failed check at MAX_REPRESENTABLE_SHARE",
        )
    return share, limit


def _validate_tolerance_fields(check: JsonObject) -> tuple[str | None, str | None]:
    raw_status = check["tolerance_status"]
    raw_reason = check["tolerance_reason"]
    status: str | None = None
    if raw_status is not None:
        status = require_string(raw_status, "tolerance status")
        if status not in TOLERANCE_STATUSES:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown output check tolerance status")
    reason: str | None = None
    if raw_reason is not None:
        reason = require_string(raw_reason, "tolerance reason")
        if reason not in TOLERANCE_REASON_DESCRIPTIONS:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown output check tolerance reason")
    if status == "no_evidence" and reason is None:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "tolerance_status no_evidence requires reason")
    if reason is not None and status != "no_evidence":
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "tolerance_reason requires status no_evidence")
    return status, reason


def _validate_passed_forward_check(check: JsonObject) -> None:
    if check["reason_code"] is not None:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "passed output check cannot carry reason_code")
    tolerance_status, _tolerance_reason = _validate_tolerance_fields(check)
    if tolerance_status not in {"passed", "no_evidence"}:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "passed output check requires explicit tolerance_status passed or no_evidence",
        )
    metrics = _validate_smoke_metrics(check, required=True, allow_lower_bound=False)
    if metrics is None or metrics[0] > metrics[1]:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "passed output check difference share exceeds limit"
        )


def _has_smoke_metric_fields(check: JsonObject) -> bool:
    return check["difference_share_lower_bound"] is not False or any(
        check[field] is not None
        for field in (
            "largest_difference_share_of_median",
            "limit_share_of_median",
            "distinct_example_count",
        )
    )


def _validate_failed_forward_check(check: JsonObject) -> None:
    reason = check["reason_code"]
    if not isinstance(reason, str) or reason not in FAILED_OUTPUT_CHECK_REASONS:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown failed output check reason code")
    tolerance_status, _tolerance_reason = _validate_tolerance_fields(check)
    if reason == "smoke_line_exceeded":
        metrics = _validate_smoke_metrics(check, required=True, allow_lower_bound=True)
        if metrics is None or metrics[0] <= metrics[1]:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "smoke_line_exceeded output check difference share must exceed limit",
            )
        return
    if reason == "nonfinite_output":
        if tolerance_status is not None or _has_smoke_metric_fields(check):
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "nonfinite_output check cannot carry finite metrics"
            )
        return
    if tolerance_status != "failed":
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"{reason} requires tolerance_status failed")
    if reason == "outside_derived_tolerance_no_smoke_threshold":
        if _has_smoke_metric_fields(check):
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "outside_derived_tolerance_no_smoke_threshold cannot carry comparison metrics",
            )
        return
    _validate_smoke_metrics(check, required=False, allow_lower_bound=True)


def _validate_not_checked_tolerance(reason: str, tolerance_status: str | None) -> None:
    if tolerance_status == "failed":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "not_checked output check cannot claim a failed tolerance verdict",
        )
    if tolerance_status == "passed" and reason not in {
        "no_network_smoke_threshold",
        ZERO_REFERENCE_MEDIAN_REASON,
    }:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "not_checked output check can carry passed tolerance only with "
            "a missing 10% reference line",
        )
    if reason == "tolerance_no_evidence" and tolerance_status != "no_evidence":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "tolerance_no_evidence output check requires tolerance_reason"
        )
    if reason == "did_not_run" and tolerance_status is not None:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "did_not_run output check cannot carry tolerance_reason"
        )


def _validate_not_checked_forward_check(check: JsonObject, row: JsonObject) -> None:
    reason = check["reason_code"]
    if not isinstance(reason, str) or reason not in NOT_CHECKED_FORWARD_REASONS:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown not_checked output check reason code")
    if row["outcome"] == "did_not_run" and reason != "did_not_run":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "did_not_run forward row must record output_check did_not_run"
        )
    if row["outcome"] != "did_not_run" and reason == "did_not_run":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "executed forward row cannot record output_check did_not_run"
        )
    if _has_smoke_metric_fields(check):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "not_checked output check cannot carry comparison metrics"
        )
    tolerance_status, _tolerance_reason = _validate_tolerance_fields(check)
    _validate_not_checked_tolerance(reason, tolerance_status)


def _validate_forward_output_check(check: JsonObject, row: JsonObject) -> None:
    if check["scope"] != FORWARD_OUTPUT_CHECK_SCOPE:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "forward output check scope is invalid")
    raw_rep = check["repeatability"]
    if raw_rep is not None:
        if row["outcome"] == "did_not_run":
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "did_not_run forward row cannot carry repeatability evidence"
            )
        rep = require_object(raw_rep, "output check repeatability")
        _validate_repeatability(
            rep,
            row,
            expected_scope=REPEATABILITY_FINAL_FORWARD_OUTPUT,
            label="forward",
        )
        if rep["status"] != "mismatched":
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "forward repeatability record is permitted only for mismatched repeats",
            )
    outcome = check["outcome"]
    if outcome not in OUTPUT_CHECK_OUTCOMES:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown public output check outcome")
    if row["outcome"] == "did_not_run" and outcome != "not_checked":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "did_not_run forward row cannot claim an output check verdict"
        )
    if outcome == "passed":
        _validate_passed_forward_check(check)
    elif outcome == "failed":
        _validate_failed_forward_check(check)
    else:
        _validate_not_checked_forward_check(check, row)


def validate_output_check(check: JsonObject, *, row: JsonObject, route: PublicResultRoute) -> None:
    """Fail-closed validation of the public result row's closed output_check object."""
    require_exact_fields(check, OUTPUT_CHECK_FIELDS, "public output check")
    if row["operation"] == "ordinary_train_session_completed_work_v1":
        _validate_training_output_check(check, row, route)
        return
    _validate_forward_output_check(check, row)


__all__ = [
    "FAILED_OUTPUT_CHECK_REASONS",
    "FORWARD_OUTPUT_CHECK_SCOPE",
    "MAX_DECIMAL_LENGTH",
    "MAX_PUBLIC_REPEAT_COUNT",
    "MAX_REPRESENTABLE_SHARE",
    "MIN_REPEATABILITY_STARTS",
    "NOT_CHECKED_FORWARD_REASONS",
    "OUTPUT_CHECK_DISTINCT_EXAMPLES",
    "OUTPUT_CHECK_FIELDS",
    "OUTPUT_CHECK_OUTCOMES",
    "PYTORCH_ENGINE_IDS",
    "REPEATABILITY_FIELDS",
    "REPEATABILITY_FINAL_FORWARD_OUTPUT",
    "REPEATABILITY_FULL_STATE",
    "REPEATABILITY_STATUSES",
    "REPEATABILITY_WEIGHTS_ONLY",
    "SMOKE_LIMIT_SHARE",
    "TOLERANCE_REASON_DESCRIPTIONS",
    "TOLERANCE_STATUSES",
    "TRAINING_LABEL",
    "TRAINING_NOT_CHECKED_REASON",
    "TRAINING_OUTPUT_CHECK_SCOPE",
    "SmokeMetrics",
    "forward_output_check",
    "forward_repeatability_from_report",
    "parse_bounded_decimal",
    "training_output_check",
    "validate_output_check",
]
