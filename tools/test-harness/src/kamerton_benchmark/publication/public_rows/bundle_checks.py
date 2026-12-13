"""Extract closed public output_check records from verified forward and training bundles."""

from __future__ import annotations

from pathlib import Path

from ...forward_session import reference_check
from ...forward_session.reference.line_judge import (
    evaluate_reference_line,
    tolerance_verdict,
    validated_maximum_difference,
)
from ...forward_session.reference.words import (
    TOLERANCE_NO_EVIDENCE_PREFIX,
    ZERO_REFERENCE_MEDIAN_REASON,
)
from ...forward_session.reference_record import load_reference_check
from ...jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)
from .output_check import (
    MAX_REPRESENTABLE_SHARE,
    MIN_REPEATABILITY_STARTS,
    NOT_CHECKED_FORWARD_REASONS,
    OUTPUT_CHECK_DISTINCT_EXAMPLES,
    PYTORCH_ENGINE_IDS,
    REPEATABILITY_FULL_STATE,
    REPEATABILITY_WEIGHTS_ONLY,
    SMOKE_LIMIT_SHARE,
    TOLERANCE_REASON_DESCRIPTIONS,
    TRAINING_LABEL,
    SmokeMetrics,
    forward_output_check,
    forward_repeatability_from_report,
    parse_bounded_decimal,
    training_output_check,
)
from .routes import PublicResultRoute

_REFERENCE_LINE_FIELDS = frozenset(
    {
        "reference_median_magnitude",
        "largest_difference_share_of_median",
        "limit_share_of_median",
        "difference_share_lower_bound",
        "distinct_example_count",
        "exceeded",
    }
)
_MISSING_LINE_REASONS = frozenset({"no_network_smoke_threshold", ZERO_REFERENCE_MEDIAN_REASON})
_NO_SMOKE_THRESHOLD_REASONS = frozenset(
    {"no_network_smoke_threshold", "outside_derived_tolerance_no_smoke_threshold"}
)


def _record_tolerance_verdict(
    record: JsonObject, comparisons: list[JsonObject]
) -> tuple[str | None, str | None]:
    if "tolerance_status" not in record or "tolerance_reason" not in record:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "reference check record lacks explicit tolerance_status and tolerance_reason",
        )
    tolerances = [require_object(item.get("tolerance"), "tolerance") for item in comparisons]
    try:
        derived_status, derived_reason = tolerance_verdict(tolerances)
    except BenchmarkError as error:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", str(error)) from error
    if derived_reason is not None and derived_reason not in TOLERANCE_REASON_DESCRIPTIONS:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", f"unsupported tolerance reason: {derived_reason}"
        )
    if record["tolerance_status"] != derived_status or record["tolerance_reason"] != derived_reason:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "reference check tolerance verdict contradicts recorded comparisons",
        )
    return derived_status, derived_reason


def _verify_reference_line_values(
    line: JsonObject, max_diff: float | None, median: float | None
) -> None:
    if max_diff is None:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "reference check reference_line requires recorded comparisons"
        )
    if median is None or median <= 0.0:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "reference check has no positive bound answer median"
        )
    try:
        expected = evaluate_reference_line(max_diff, median)
    except BenchmarkError as error:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", str(error)) from error
    if line != expected.as_dict():
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "reference check reference_line contradicts maximum difference and bound answer median",
        )


def _verify_missing_reference_line(root: Path, bundle: Path, reason: object) -> None:
    if reason == ZERO_REFERENCE_MEDIAN_REASON and (
        reference_check.bound_reference_median(root, bundle) != 0.0
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "zero_reference_median requires a zero bound answer median"
        )
    if reason in _NO_SMOKE_THRESHOLD_REASONS and (
        reference_check.bound_reference_median(root, bundle) is not None
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "no_network_smoke_threshold contradicts an available bound answer median",
        )


def _record_reference_line(
    root: Path, bundle: Path, record: JsonObject, comparisons: list[JsonObject]
) -> tuple[SmokeMetrics | None, bool | None]:
    if "reference_line" not in record:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "reference check record lacks explicit reference_line"
        )
    try:
        max_diff = validated_maximum_difference(comparisons) if comparisons else None
    except BenchmarkError as error:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", str(error)) from error
    raw_line = record["reference_line"]
    if raw_line is None:
        _verify_missing_reference_line(root, bundle, record.get("reason"))
        return None, None
    line = require_object(raw_line, "reference check reference_line")
    require_exact_fields(line, _REFERENCE_LINE_FIELDS, "reference check reference_line")
    parse_bounded_decimal(
        line["reference_median_magnitude"],
        "reference check median magnitude",
        strictly_positive=True,
    )
    share = parse_bounded_decimal(
        line["largest_difference_share_of_median"],
        "reference check difference share",
        strictly_positive=False,
    )
    limit = parse_bounded_decimal(
        line["limit_share_of_median"], "reference check limit share", strictly_positive=True
    )
    if line["limit_share_of_median"] != SMOKE_LIMIT_SHARE:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "reference check limit share must be 0.1")
    count = line["distinct_example_count"]
    if type(count) is not int or count != OUTPUT_CHECK_DISTINCT_EXAMPLES:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "reference check distinct_example_count must be 251"
        )
    lower_bound, exceeded = line["difference_share_lower_bound"], line["exceeded"]
    if type(lower_bound) is not bool or type(exceeded) is not bool:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "reference check line flags must be boolean")
    if exceeded != (share > limit):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "reference check exceeded flag contradicts difference share"
        )
    if lower_bound and (
        not exceeded or line["largest_difference_share_of_median"] != MAX_REPRESENTABLE_SHARE
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "reference check lower_bound requires exceeded share at MAX_REPRESENTABLE_SHARE",
        )
    _verify_reference_line_values(
        line, max_diff, reference_check.bound_reference_median(root, bundle)
    )
    return (
        SmokeMetrics(
            largest_difference_share_of_median=str(line["largest_difference_share_of_median"]),
            limit_share_of_median=SMOKE_LIMIT_SHARE,
            distinct_example_count=OUTPUT_CHECK_DISTINCT_EXAMPLES,
            difference_share_lower_bound=lower_bound,
        ),
        exceeded,
    )


def _passed_forward_check(
    raw_reason: object,
    metrics: SmokeMetrics | None,
    line_exceeded: bool | None,
    tolerance_status: str | None,
    tolerance_reason: str | None,
) -> JsonObject:
    if line_exceeded is True:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "within_tolerance reference check cannot exceed the 10% limit"
        )
    if tolerance_status == "failed":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "within_tolerance reference check contradicts failed tolerance status",
        )
    if tolerance_status is None:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "within_tolerance reference check lacks an explicit tolerance status",
        )
    if metrics is None:
        if (
            tolerance_status == "passed"
            and isinstance(raw_reason, str)
            and raw_reason in _MISSING_LINE_REASONS
        ):
            return forward_output_check(
                outcome="not_checked",
                reason_code=str(raw_reason),
                tolerance_status="passed",
            )
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "251-example network reference answer is unavailable for 10% output check",
        )
    return forward_output_check(
        outcome="passed",
        metrics=metrics,
        tolerance_status=tolerance_status,
        tolerance_reason=tolerance_reason,
    )


def _failed_forward_check(
    raw_reason: object,
    metrics: SmokeMetrics | None,
    line_exceeded: bool | None,
    tolerance_status: str | None,
    tolerance_reason: str | None,
) -> JsonObject:
    if raw_reason == "smoke_line_exceeded":
        if metrics is None or line_exceeded is not True:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "smoke_line_exceeded reference check requires an exceeded 10% comparison",
            )
        return forward_output_check(
            outcome="failed",
            reason_code="smoke_line_exceeded",
            metrics=metrics,
            tolerance_status=tolerance_status,
            tolerance_reason=tolerance_reason,
        )
    if raw_reason == "outside_derived_tolerance":
        if tolerance_status != "failed":
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "outside_derived_tolerance requires failed tolerance status",
            )
        return forward_output_check(
            outcome="failed",
            reason_code="outside_derived_tolerance",
            metrics=metrics,
            tolerance_status="failed",
        )
    if raw_reason == "outside_derived_tolerance_no_smoke_threshold":
        if tolerance_status != "failed" or metrics is not None:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "outside_derived_tolerance_no_smoke_threshold contradicts recorded line or verdict",
            )
        return forward_output_check(
            outcome="failed",
            reason_code="outside_derived_tolerance_no_smoke_threshold",
            tolerance_status="failed",
        )
    raise BenchmarkError(
        "BENCH_PUBLIC_RESULT", f"unsupported reference check failure reason: {raw_reason}"
    )


def _not_checked_forward_check(
    raw_reason: object,
    metrics: SmokeMetrics | None,
    line_exceeded: bool | None,
    tolerance_status: str | None,
    tolerance_reason: str | None,
) -> JsonObject:
    if line_exceeded is True:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "not_assessed reference check cannot exceed the 10% limit"
        )
    if isinstance(raw_reason, str) and raw_reason in _MISSING_LINE_REASONS:
        if metrics is not None:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "missing-line reference check cannot carry 10% comparison metrics",
            )
        if tolerance_status == "failed":
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "not_assessed reference check cannot carry a failed tolerance verdict",
            )
        return forward_output_check(
            outcome="not_checked",
            reason_code=str(raw_reason),
            tolerance_status=tolerance_status,
            tolerance_reason=tolerance_reason,
        )
    if tolerance_status in {"passed", "failed"}:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "not_assessed reference check cannot carry a tolerance verdict"
        )
    if isinstance(raw_reason, str) and raw_reason.startswith(TOLERANCE_NO_EVIDENCE_PREFIX):
        return forward_output_check(
            outcome="not_checked",
            reason_code="tolerance_no_evidence",
            tolerance_status=tolerance_status,
            tolerance_reason=tolerance_reason,
        )
    if (
        isinstance(raw_reason, str)
        and raw_reason in NOT_CHECKED_FORWARD_REASONS
        and raw_reason != "did_not_run"
    ):
        return forward_output_check(
            outcome="not_checked",
            reason_code=raw_reason,
            tolerance_status=tolerance_status,
            tolerance_reason=tolerance_reason,
        )
    raise BenchmarkError("BENCH_PUBLIC_RESULT", f"unsupported reference check reason: {raw_reason}")


def forward_output_check_from_bundle(
    root: Path,
    bundle: Path,
    *,
    report: JsonObject | None = None,
    declared_repeatable: bool = False,
) -> JsonObject:
    """Derive the closed public output_check field from a verified forward result bundle."""
    repeatability = forward_repeatability_from_report(
        report, declared_repeatable=declared_repeatable
    )
    base = _forward_reference_check_from_bundle(root, bundle)
    return {**base, "repeatability": repeatability} if repeatability is not None else base


def _forward_reference_check_from_bundle(root: Path, bundle: Path) -> JsonObject:
    record = load_reference_check(bundle)
    if record is None:
        return forward_output_check(
            outcome="not_checked",
            reason_code="no_reference_check_recorded",
            tolerance_status=None,
        )
    raw_outcome = require_string(record.get("outcome"), "reference check outcome")
    raw_reason = record.get("reason")
    if raw_outcome == "outside_tolerance" and raw_reason == "nonfinite_output":
        return forward_output_check(
            outcome="failed", reason_code="nonfinite_output", tolerance_status=None
        )
    raw_comparisons = require_array(record.get("comparisons", []), "reference check comparisons")
    comparisons = [require_object(item, "comparison") for item in raw_comparisons]
    tolerance_status, tolerance_reason = _record_tolerance_verdict(record, comparisons)
    metrics, line_exceeded = _record_reference_line(root, bundle, record, comparisons)
    if raw_outcome == "within_tolerance":
        return _passed_forward_check(
            raw_reason, metrics, line_exceeded, tolerance_status, tolerance_reason
        )
    if raw_outcome == "outside_tolerance":
        return _failed_forward_check(
            raw_reason, metrics, line_exceeded, tolerance_status, tolerance_reason
        )
    if raw_outcome in {"not_assessed", "no_evidence"}:
        return _not_checked_forward_check(
            raw_reason, metrics, line_exceeded, tolerance_status, tolerance_reason
        )
    raise BenchmarkError(
        "BENCH_PUBLIC_RESULT", f"unsupported reference check outcome: {raw_outcome}"
    )


def _repeatability_observation(raw: JsonObject, report: JsonObject) -> JsonObject | None:
    raw_ts = raw.get("train_session")
    report_ts = report.get("train_session")
    raw_obs = raw_ts.get("repeatability_observation") if isinstance(raw_ts, dict) else None
    report_obs = report_ts.get("repeatability_observation") if isinstance(report_ts, dict) else None
    if raw_obs is not None and not isinstance(raw_obs, dict):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "raw repeatability observation must be object")
    if report_obs is not None and not isinstance(report_obs, dict):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "report repeatability observation must be object"
        )
    if raw_obs is not None and report_obs is not None and raw_obs != report_obs:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training repeatability observation differs between raw and report",
        )
    return raw_obs if raw_obs is not None else report_obs


def _verify_step_groups(obs: JsonObject, expected_key: str, tokens: list[str]) -> tuple[int, bool]:
    raw_groups = require_array(obs.get("step_groups"), "repeatability step_groups")
    seen_tokens: list[str] = []
    comparable_count = 0
    mismatch = False
    for entry in raw_groups:
        group = require_object(entry, "repeatability step group")
        group_digests = [
            require_string(item, expected_key)
            for item in require_array(group.get(expected_key), expected_key)
        ]
        seen_tokens.extend(group_digests)
        comparable = len(group_digests) >= MIN_REPEATABILITY_STARTS
        group_match = len(set(group_digests)) <= 1
        if group.get("comparable") is not comparable or group.get("start_count") != len(
            group_digests
        ):
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "training repeatability step group contradicts digests"
            )
        expected_match = group_match if comparable else None
        if group.get("all_match") is not expected_match:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "training repeatability flags contradict recorded digests"
            )
        if comparable:
            comparable_count += len(group_digests)
            if not group_match:
                mismatch = True
    if sorted(seen_tokens) != sorted(tokens):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "training repeatability step groups omit or add digests"
        )
    return comparable_count, mismatch


def training_output_check_from_bundle(
    raw: JsonObject, report: JsonObject, route: PublicResultRoute
) -> JsonObject:
    """Derive the closed training output_check and verified repeatability summary from a bundle."""
    obs = _repeatability_observation(raw, report)
    if obs is None:
        return training_output_check()
    is_pytorch = route.engine_id in PYTORCH_ENGINE_IDS
    expected_key = "trained_weights_digests" if is_pytorch else "final_state_digests"
    other_key = "final_state_digests" if is_pytorch else "trained_weights_digests"
    if obs.get(other_key) is not None:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "training repeatability digest key differs from route"
        )
    expected_scope = TRAINING_LABEL if is_pytorch else None
    raw_digests = obs.get(expected_key)
    if raw_digests is None:
        return training_output_check()
    digests = require_array(raw_digests, expected_key)
    if obs.get("training_proof_scope") != expected_scope:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "training repeatability proof scope differs")
    tokens = [require_string(item, expected_key) for item in digests]
    expected_digest_scope = "trained_weights_only" if is_pytorch else "final_state"
    if obs.get("digest_scope") != expected_digest_scope:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "training repeatability digest scope differs")
    comparable_count, mismatch = _verify_step_groups(obs, expected_key, tokens)
    expected_status = (
        "not_assessed"
        if comparable_count < MIN_REPEATABILITY_STARTS
        else ("mismatch" if mismatch else "matched")
    )
    expected_all_match: bool | None = (
        None if comparable_count < MIN_REPEATABILITY_STARTS else (not mismatch)
    )
    if (
        obs.get("comparable_start_count") != comparable_count
        or obs.get("comparison_status") != expected_status
        or obs.get("all_match") is not expected_all_match
        or obs.get("mismatch_observed") is not mismatch
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "training repeatability flags contradict recorded digests"
        )
    public_status = (
        "not_assessed"
        if expected_status == "not_assessed"
        else ("mismatched" if mismatch else "matched")
    )
    repeatability: JsonObject = {
        "status": public_status,
        "scope": REPEATABILITY_WEIGHTS_ONLY if is_pytorch else REPEATABILITY_FULL_STATE,
        "repeat_count": comparable_count,
        **(
            {"declared_repeatable": True}
            if public_status == "mismatched" and obs.get("declared_repeatable") is True
            else {}
        ),
    }
    return training_output_check(repeatability=repeatability)
