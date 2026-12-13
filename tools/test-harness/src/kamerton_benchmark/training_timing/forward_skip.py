"""Conditional training skip rule resolved from same-run answer-checked forward evidence.

When a route's matching same-run forward point has its answers checked within tolerance and one
forward pass took strictly longer than the forward scored-run budget (600 s), training at that
network and batch size is not attempted and its row reports "not attempted at this size" linked to
that forward evidence. When the matching forward point is missing, failed, or its answer check did
not pass, training is attempted under normal limits and the row records why the forward comparison
was unavailable (never "too slow").
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from ..forward_session.reference_record import load_reference_check
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..time_budget.measurement_selection import forward_session_parameters
from ..time_budget.time_budget_core import MAXIMUM_SCORED_RUN_BUDGET_SECONDS
from .forward_skip_core import (
    FORWARD_COMPARISON_UNAVAILABLE_CODES,
    FORWARD_COMPARISON_UNAVAILABLE_DESCRIPTIONS,
    FORWARD_SKIP_FILE_PREFIX,
    FORWARD_SKIP_REASON_CODE,
    FORWARD_SKIP_ROW_TEXT,
    FORWARD_SKIP_RULE,
    FORWARD_SKIP_SCHEMA,
    FORWARD_SKIP_STATUS,
    NS_PER_SECOND,
    UNAVAILABLE_ANSWER_CHECK,
    UNAVAILABLE_NO_SUMMARY,
    UNAVAILABLE_POINT_FAILED,
    UNAVAILABLE_POINT_MISSING,
    UNAVAILABLE_RUN_IDENTITY,
    ForwardPassResolution,
    ForwardSkipIdentity,
    bundle_run_identity,
    canonical_machine_identity,
    forward_skip_filename,
    parse_positive_decimal,
    read_canonical_summary,
    require_commit_hex,
    resolve_forward_bundle,
    summary_file_ref,
    summary_median_matches,
    summary_profile_id,
    validate_forward_pass_condition,
)
from .forward_skip_verify import (
    public_forward_comparison_from_record,
    public_forward_evidence_from_record,
    validate_forward_evidence_shape,
    verify_persisted_forward_skip,
)
from .training_profiles import TrainingProfile


@dataclass(frozen=True, slots=True)
class ForwardConditionSpec:
    """Inputs binding one training point's forward-pass condition to route, profile, and run."""

    route_id: str
    forward_plan_id: str
    profile: TrainingProfile
    source_commit: str
    machine_identity: JsonObject


def build_forward_pass_condition(policy: JsonObject, spec: ForwardConditionSpec) -> JsonObject:
    """Write the conditional forward-pass skip rule from the authenticated measurement policy."""
    fwd_params = forward_session_parameters(policy, inference_cycle_length=1, change={})
    fwd_budget = require_object(fwd_params["session_time_budget"], "forward time budget")
    limit_seconds = require_integer(
        fwd_budget["scored_run_budget_seconds"],
        1,
        MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
        "forward scored_run_budget_seconds",
    )
    commit = require_commit_hex(
        spec.source_commit, "expected_source_commit", error_code="BENCH_TRAINING_PLANS"
    )
    machine = canonical_machine_identity(spec.machine_identity)
    if machine is None:
        raise BenchmarkError(
            "BENCH_TRAINING_PLANS", "training plan requires a valid canonical machine identity"
        )
    return {
        "rule": FORWARD_SKIP_RULE,
        "forward_pass_limit_seconds": limit_seconds,
        "require_forward_answer_check": True,
        "matching_route_id": spec.route_id,
        "matching_forward_plan_id": spec.forward_plan_id,
        "matching_network_id": spec.profile.workload.network_id,
        "matching_batch_size": spec.profile.workload.batch_size,
        "matching_forward_profile_id": spec.profile.workload.diagnostic_id,
        "expected_source_commit": commit,
        "expected_machine_identity": machine,
    }


def _unavailable_resolution(code: str, forward_profile_id: str) -> ForwardPassResolution:
    return ForwardPassResolution(
        decision="attempt_training",
        forward_evidence=None,
        forward_comparison={
            "status": "unavailable",
            "reason_code": code,
            "reason": FORWARD_COMPARISON_UNAVAILABLE_DESCRIPTIONS[code],
            "forward_profile_id": forward_profile_id,
        },
    )


def _matching_summary_entries(
    root: Path,
    condition: JsonObject,
    forward_summaries: Sequence[Path],
) -> list[tuple[Path, bytes, JsonObject]]:
    target_profile = require_string(condition["matching_forward_profile_id"], "forward profile")
    target_route = require_string(condition["matching_route_id"], "route id")
    target_plan = require_string(condition["matching_forward_plan_id"], "forward plan id")
    matches: list[tuple[Path, bytes, JsonObject]] = []
    for summary_path in forward_summaries:
        summary, raw_bytes = read_canonical_summary(summary_path)
        if summary_profile_id(root, summary) != target_profile:
            continue
        for item in require_array(summary["routes"], "summary routes"):
            row = require_object(item, "summary route")
            if row.get("route_id") == target_route or row.get("plan_id") == target_plan:
                matches.append((summary_path, raw_bytes, row))
    if len(matches) > 1:
        raise BenchmarkError(
            "BENCH_TRAINING_RUN",
            f"multiple forward summaries matched {target_route} at {target_profile}",
        )
    return matches


@dataclass(frozen=True, slots=True)
class _VerifiedForwardObservation:
    report_sha256: str
    median_ns: Decimal
    median_text: str
    source_commit: str
    machine_identity: JsonObject


def _load_bundle_report(
    root: Path, summary_path: Path, entry: JsonObject, expected_plan_id: str
) -> tuple[Path, bytes, JsonObject] | None:
    bundle_text = entry.get("result_bundle")
    if entry.get("status") != "succeeded" or not isinstance(bundle_text, str) or not bundle_text:
        return None
    bundle_dir = resolve_forward_bundle(root, summary_path, bundle_text)
    report_path = bundle_dir / "report.json" if bundle_dir is not None else None
    if (
        bundle_dir is None
        or report_path is None
        or report_path.is_symlink()
        or not report_path.is_file()
    ):
        return None
    report_bytes = read_regular_file(report_path)
    report = load_json(report_path, "forward report", canonical=True, document_kind="report")
    if report.get("plan_id") != expected_plan_id:
        return None
    return bundle_dir, report_bytes, report


def _read_verified_forward_median(
    root: Path,
    summary_path: Path,
    entry: JsonObject,
    *,
    condition: JsonObject,
) -> tuple[str | None, _VerifiedForwardObservation | None]:
    """Return (unavailable_code, verified_observation) for one forward summary entry."""
    expected_plan_id = (
        f"{condition['matching_forward_plan_id']}-{condition['matching_forward_profile_id']}"
    )
    loaded = _load_bundle_report(root, summary_path, entry, expected_plan_id)
    if loaded is None:
        return UNAVAILABLE_POINT_FAILED, None
    bundle_dir, report_bytes, report = loaded
    run_id = bundle_run_identity(bundle_dir, report)
    if (
        run_id is None
        or run_id[0] != condition["expected_source_commit"]
        or run_id[1] != condition["expected_machine_identity"]
    ):
        return UNAVAILABLE_RUN_IDENTITY, None
    summary_check = entry.get("reference_check")
    bundle_check = load_reference_check(bundle_dir)
    if (
        (isinstance(summary_check, dict) and summary_check.get("outcome") != "within_tolerance")
        or bundle_check is None
        or bundle_check.get("outcome") != "within_tolerance"
    ):
        return UNAVAILABLE_ANSWER_CHECK, None
    speed = report.get("inference_speed")
    median_ns = (
        parse_positive_decimal(speed.get("median_ns"))
        if isinstance(speed, dict) and speed.get("status") == "observed"
        else None
    )
    if (
        median_ns is None
        or not isinstance(speed, dict)
        or not summary_median_matches(entry, str(speed["median_ns"]))
    ):
        return UNAVAILABLE_POINT_FAILED, None
    return None, _VerifiedForwardObservation(
        report_sha256=sha256_bytes(report_bytes),
        median_ns=median_ns,
        median_text=str(speed["median_ns"]),
        source_commit=run_id[0],
        machine_identity=run_id[1],
    )


def _evaluate_bundle_for_condition(
    root: Path,
    condition: JsonObject,
    summary_path: Path,
    summary_bytes: bytes,
    entry: JsonObject,
) -> ForwardPassResolution:
    target_profile = require_string(condition["matching_forward_profile_id"], "forward profile")
    target_route = require_string(condition["matching_route_id"], "route id")
    target_plan = require_string(condition["matching_forward_plan_id"], "forward plan id")
    limit_seconds = require_integer(
        condition["forward_pass_limit_seconds"],
        1,
        MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
        "forward limit",
    )
    expected_plan_id = f"{target_plan}-{target_profile}"
    unavailable, obs = _read_verified_forward_median(root, summary_path, entry, condition=condition)
    if unavailable is not None or obs is None:
        return _unavailable_resolution(unavailable or UNAVAILABLE_POINT_FAILED, target_profile)
    evidence: JsonObject = {
        "forward_summary": summary_file_ref(root, summary_path, summary_bytes),
        "forward_route_id": target_route,
        "forward_plan_id": expected_plan_id,
        "forward_profile_id": target_profile,
        "forward_result_bundle": str(entry["result_bundle"]),
        "forward_report_sha256": obs.report_sha256,
        "forward_pass_median_ns": obs.median_text,
        "forward_pass_limit_seconds": limit_seconds,
        "answer_check_outcome": "within_tolerance",
        "forward_source_commit": obs.source_commit,
        "forward_machine_identity": obs.machine_identity,
    }
    if obs.median_ns > Decimal(limit_seconds) * NS_PER_SECOND:
        return ForwardPassResolution(
            decision="skip_training",
            forward_evidence=evidence,
            forward_comparison={
                "status": "exceeded_limit",
                "reason": FORWARD_SKIP_ROW_TEXT,
                "forward_profile_id": target_profile,
                "forward_pass_median_ns": obs.median_text,
                "forward_pass_limit_seconds": limit_seconds,
            },
        )
    return ForwardPassResolution(
        decision="attempt_training",
        forward_evidence=evidence,
        forward_comparison={
            "status": "within_limit",
            "forward_profile_id": target_profile,
            "forward_pass_median_ns": obs.median_text,
            "forward_pass_limit_seconds": limit_seconds,
        },
    )


def resolve_forward_pass_condition(
    root: Path,
    condition: JsonValue,
    forward_summaries: Sequence[Path],
) -> ForwardPassResolution:
    """Resolve one training point's forward-pass condition against same-run forward summaries."""
    validated = validate_forward_pass_condition(condition)
    target_profile = require_string(validated["matching_forward_profile_id"], "forward profile")
    if not forward_summaries:
        return _unavailable_resolution(UNAVAILABLE_NO_SUMMARY, target_profile)
    matches = _matching_summary_entries(root, validated, forward_summaries)
    if not matches:
        return _unavailable_resolution(UNAVAILABLE_POINT_MISSING, target_profile)
    summary_path, raw_bytes, entry = matches[0]
    return _evaluate_bundle_for_condition(root, validated, summary_path, raw_bytes, entry)


__all__ = [
    "FORWARD_COMPARISON_UNAVAILABLE_CODES",
    "FORWARD_COMPARISON_UNAVAILABLE_DESCRIPTIONS",
    "FORWARD_SKIP_FILE_PREFIX",
    "FORWARD_SKIP_REASON_CODE",
    "FORWARD_SKIP_ROW_TEXT",
    "FORWARD_SKIP_RULE",
    "FORWARD_SKIP_SCHEMA",
    "FORWARD_SKIP_STATUS",
    "UNAVAILABLE_ANSWER_CHECK",
    "UNAVAILABLE_NO_SUMMARY",
    "UNAVAILABLE_POINT_FAILED",
    "UNAVAILABLE_POINT_MISSING",
    "UNAVAILABLE_RUN_IDENTITY",
    "ForwardConditionSpec",
    "ForwardPassResolution",
    "ForwardSkipIdentity",
    "build_forward_pass_condition",
    "canonical_machine_identity",
    "forward_skip_filename",
    "public_forward_comparison_from_record",
    "public_forward_evidence_from_record",
    "resolve_forward_pass_condition",
    "validate_forward_evidence_shape",
    "validate_forward_pass_condition",
    "verify_persisted_forward_skip",
]
