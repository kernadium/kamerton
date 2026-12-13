"""Repeatability, forbidden-phrase, overflow, and missing-threshold output_check export tests."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import reference_check
from kamerton_benchmark.forward_session.reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
    UNTRACED_BATCH_REASON,
)
from kamerton_benchmark.forward_session.reference.line_judge import (
    SmokePolicy,
    evaluate_check_outcome,
    evaluate_reference_line,
)
from kamerton_benchmark.forward_session.reference.words import ZERO_REFERENCE_MEDIAN_REASON
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    TrainingResultRequest,
    public_forward_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    FORWARD_OUTPUT_CHECK_SCOPE,
    MAX_REPRESENTABLE_SHARE,
    REPEATABILITY_FULL_STATE,
    REPEATABILITY_WEIGHTS_ONLY,
    TRAINING_LABEL,
    TRAINING_NOT_CHECKED_REASON,
    TRAINING_OUTPUT_CHECK_SCOPE,
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.validation import validate_public_result

from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)
from publication.test_public_result_output_check import (
    forward_row,
    smoke_metrics,
    training_row,
    write_sidecar_check,
)

_FORBIDDEN_PHRASES = ("unqualified", "not eligible for publication")


@dataclass(frozen=True, slots=True)
class _TrainingRepeatabilityCase:
    route_id: str
    plan_path: str
    digest_key: str
    other_digest_key: str
    proof_scope: str | None
    expected_scope: str


@dataclass(frozen=True, slots=True)
class _OverflowCase:
    max_diff: float
    median: float
    expected_share: str
    expected_lower_bound: bool


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _TrainingRepeatabilityCase(
                route_id="cpp-hip",
                plan_path="benchmarks/plans/cpp-hip-forward-session.json",
                digest_key="final_state_digests",
                other_digest_key="trained_weights_digests",
                proof_scope=None,
                expected_scope=REPEATABILITY_FULL_STATE,
            ),
            id="ranked-full-state",
        ),
        pytest.param(
            _TrainingRepeatabilityCase(
                route_id="pytorch_rocm_bf16",
                plan_path="benchmarks/plans/comparison-anchors/pytorch_rocm_bf16.json",
                digest_key="trained_weights_digests",
                other_digest_key="final_state_digests",
                proof_scope=TRAINING_LABEL,
                expected_scope=REPEATABILITY_WEIGHTS_ONLY,
            ),
            id="pytorch-weights-only",
        ),
    ],
)
def test_should_extract_training_repeatability_and_refuse_contradictions_when_projected(
    monkeypatch: pytest.MonkeyPatch, case: _TrainingRepeatabilityCase
) -> None:
    # Given: a verified training bundle with matching repeats for a ranked or PyTorch route.
    bundle = ROOT / "private-controlled-bundle-fixture"
    _plan_id, _profile, raw, report = _controlled_bundle_documents(root=ROOT, training=True)
    profile = "network_2_batch16384_adamw32"
    plan_doc = load_json(ROOT / case.plan_path, "registered training route plan")
    report["requested_execution"] = require_object(plan_doc["requested_execution"], "execution")
    report["plan_id"] = f"{case.route_id}-training-{profile}"
    digest_scope = "trained_weights_only" if case.proof_scope is not None else "final_state"
    repeat_obs: JsonObject = {
        "declared_repeatable": True,
        "digest_scope": digest_scope,
        case.digest_key: ["a" * 64, "a" * 64],
        "comparable_start_count": 2,
        "comparison_status": "matched",
        "step_groups": [
            {
                "completed_total_work": 10,
                "start_count": 2,
                "comparable": True,
                "all_match": True,
                case.digest_key: ["a" * 64, "a" * 64],
            }
        ],
        "all_match": True,
        "mismatch_observed": False,
        **({"training_proof_scope": case.proof_scope} if case.proof_scope is not None else {}),
    }
    raw["train_session"] = {"repeatability_observation": repeat_obs}
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: projecting valid repeats, contradictory flags, and mismatched route digest keys.
    row = public_training_result_row(TrainingResultRequest(ROOT, bundle, case.route_id, profile))
    # Then: matching repeats populate output_check; contradictions and wrong keys fail closed.
    assert row["output_check"] == {
        "outcome": "not_checked",
        "scope": TRAINING_OUTPUT_CHECK_SCOPE,
        "reason_code": TRAINING_NOT_CHECKED_REASON,
        "largest_difference_share_of_median": None,
        "limit_share_of_median": None,
        "difference_share_lower_bound": False,
        "tolerance_status": None,
        "tolerance_reason": None,
        "distinct_example_count": None,
        "repeatability": {"status": "matched", "scope": case.expected_scope, "repeat_count": 2},
    }
    contradictory = deepcopy(repeat_obs)
    contradictory[case.digest_key] = ["a" * 64, "b" * 64]
    require_object(require_array(contradictory["step_groups"], "groups")[0], "group")[
        case.digest_key
    ] = ["a" * 64, "b" * 64]
    raw["train_session"] = {"repeatability_observation": contradictory}
    with pytest.raises(BenchmarkError, match="contradict recorded digests") as caught:
        public_training_result_row(TrainingResultRequest(ROOT, bundle, case.route_id, profile))
    assert caught.value.code == "BENCH_PUBLIC_RESULT"
    wrong_key = deepcopy(repeat_obs)
    wrong_key[case.other_digest_key] = ["a" * 64, "a" * 64]
    raw["train_session"] = {"repeatability_observation": wrong_key}
    with pytest.raises(BenchmarkError, match="digest key differs from route") as caught_key:
        public_training_result_row(TrainingResultRequest(ROOT, bundle, case.route_id, profile))
    assert caught_key.value.code == "BENCH_PUBLIC_RESULT"


def test_should_never_emit_forbidden_publication_phrases_when_exporting_public_rows() -> None:
    # Given: public forward and training rows covering passed, failed, unchecked, and unusable.
    rows = (
        forward_row(
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            output_check=forward_output_check(
                outcome="passed",
                metrics=smoke_metrics("0.032"),
                tolerance_status="no_evidence",
                tolerance_reason=BF16_NONDISCRIMINATING_REASON,
            ),
        ),
        forward_row(
            output_check=forward_output_check(
                outcome="passed",
                metrics=smoke_metrics("0.056"),
                tolerance_status="no_evidence",
                tolerance_reason=UNTRACED_BATCH_REASON,
            ),
        ),
        forward_row(
            output_check=forward_output_check(
                outcome="failed",
                reason_code="smoke_line_exceeded",
                metrics=smoke_metrics("0.142"),
                tolerance_status="no_evidence",
                tolerance_reason=UNTRACED_BATCH_REASON,
            ),
        ),
        forward_row(
            output_check=forward_output_check(
                outcome="not_checked",
                reason_code="no_reference_answer_for_this_plan",
                tolerance_status=None,
            ),
        ),
        forward_row(outcome="did_not_run", not_run_reason="out_of_memory"),
        forward_row(outcome="ran_unusable", not_run_reason="failed_precision"),
        training_row(
            output_check=training_output_check(
                repeatability={
                    "status": "matched",
                    "scope": REPEATABILITY_FULL_STATE,
                    "repeat_count": 8,
                }
            ),
        ),
        training_row(
            route_plan_id="pytorch_rocm_bf16",
            output_check=training_output_check(
                repeatability={
                    "status": "matched",
                    "scope": REPEATABILITY_WEIGHTS_ONLY,
                    "repeat_count": 8,
                }
            ),
        ),
        training_row(output_check=training_output_check()),
        training_row(outcome="did_not_run", not_run_reason="unsupported"),
        training_row(outcome="ran_unusable", not_run_reason="failed_checks"),
    )
    # When: serializing every exported public result row to canonical JSON text.
    serialized = [canonical_json_bytes(row).decode("utf-8").casefold() for row in rows]
    # Then: every row carries a closed scope and never emits forbidden publication phrases.
    assert require_object(rows[0]["output_check"], "check")["scope"] == FORWARD_OUTPUT_CHECK_SCOPE
    assert require_object(rows[6]["output_check"], "check")["scope"] == TRAINING_OUTPUT_CHECK_SCOPE
    assert (
        require_object(rows[6]["output_check"], "check")["reason_code"]
        == TRAINING_NOT_CHECKED_REASON
    )
    for payload in serialized:
        for phrase in _FORBIDDEN_PHRASES:
            assert phrase not in payload
    assert all(isinstance(json.loads(text), dict) for text in serialized)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _OverflowCase(1e30, 1.0, "1000000000000000000000000000000", False),
            id="fp32-1e30",
        ),
        pytest.param(
            _OverflowCase(1e38, 1e-38, MAX_REPRESENTABLE_SHARE, True),
            id="wider-than-field-limit",
        ),
    ],
)
def test_should_export_large_and_overflowing_finite_errors_when_exceeding_ten_percent_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _OverflowCase,
) -> None:
    # Given: large finite FP32-range differences (1e30 and 1e38 / 1e-38) exceeding the 10% line.
    line = evaluate_reference_line(case.max_diff, case.median)
    assert (line.largest_difference_share_of_median, line.difference_share_lower_bound) == (
        case.expected_share,
        case.expected_lower_bound,
    )
    bundle = tmp_path / "large-diff-bundle"
    profile_id = "diagnostic_network_2_batch16384_existing_2a_streams"
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    report["plan_id"] = f"{plan_id}-{profile_id}"
    record_fields = evaluate_check_outcome(
        [
            {
                "differences": {"maximum_absolute_difference": case.max_diff, "element_count": 1},
                "tolerance": {
                    "status": "no_evidence",
                    "reason_id": UNTRACED_BATCH_REASON,
                    "unresolved_requirement_count": 0,
                },
            }
        ],
        SmokePolicy(reference_median=0.7265625, benchmark_verdict=True),
    )
    write_sidecar_check(bundle, report, record_fields)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    monkeypatch.setattr(reference_check, "bound_reference_median", lambda *_: 0.7265625)
    # When: exporting the failed forward bundle to a closed public result row.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))
    # Then: export succeeds with visible preview speed and truthful bounded failure metrics.
    assert row["outcome"] == "preview"
    check = require_object(row["output_check"], "output_check")
    assert check["outcome"] == "failed" and check["reason_code"] == "smoke_line_exceeded"
    assert Decimal(str(check["largest_difference_share_of_median"])) > Decimal("0.1")
    assert check["difference_share_lower_bound"] is (
        Decimal(repr(case.max_diff)) / Decimal("0.7265625") > Decimal(MAX_REPRESENTABLE_SHARE)
    )
    assert validate_public_result(row, root=ROOT) == row


@pytest.mark.parametrize(
    ("derived_passed", "expected_outcome", "expected_check"),
    [
        pytest.param(
            True,
            ("not_assessed", "no_network_smoke_threshold", "not_verified"),
            {
                "outcome": "not_checked",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": "no_network_smoke_threshold",
                "largest_difference_share_of_median": None,
                "limit_share_of_median": None,
                "difference_share_lower_bound": False,
                "tolerance_status": "passed",
                "tolerance_reason": None,
                "distinct_example_count": None,
                "repeatability": None,
            },
            id="derived-passed-without-251-example-median",
        ),
        pytest.param(
            False,
            ("outside_tolerance", "outside_derived_tolerance_no_smoke_threshold", "failed"),
            {
                "outcome": "failed",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": "outside_derived_tolerance_no_smoke_threshold",
                "largest_difference_share_of_median": None,
                "limit_share_of_median": None,
                "difference_share_lower_bound": False,
                "tolerance_status": "failed",
                "tolerance_reason": None,
                "distinct_example_count": None,
                "repeatability": None,
            },
            id="derived-failed-without-251-example-median",
        ),
    ],
)
def test_should_export_missing_251_example_median_with_derived_tolerance_when_exported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    derived_passed: bool,
    expected_outcome: tuple[str, str, str],
    expected_check: JsonObject,
) -> None:
    # Given: a single-example comparison with a derived TOL-001 verdict and no 251-example median.
    comparison: JsonObject = {
        "differences": {"maximum_absolute_difference": 0.01, "element_count": 1},
        "tolerance": {"status": "derived", "passed": derived_passed},
    }
    outcome_fields = evaluate_check_outcome(
        [comparison], SmokePolicy(benchmark_verdict=True, reference_median=None)
    )
    assert (outcome_fields["outcome"], outcome_fields["reason"], outcome_fields["status"]) == (
        expected_outcome
    )
    bundle = tmp_path / f"no-median-{derived_passed}"
    profile_id = "diagnostic_network_2_batch1_existing_2a_streams"
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    report["plan_id"] = f"{plan_id}-{profile_id}"
    write_sidecar_check(bundle, report, outcome_fields)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: exporting the forward bundle into a closed public result row.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))
    # Then: measured speed stays preview-visible with both missing 10% check and tolerance verdict.
    assert row["outcome"] == "preview"
    assert require_object(row["measurements"], "measurements")["median"] is not None
    assert row["output_check"] == expected_check
    assert validate_public_result(row, root=ROOT) == row


def test_should_keep_zero_median_reason_when_ordinary_derived_check_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a passing derived tolerance with a zero network median.
    comparison: JsonObject = {
        "differences": {"maximum_absolute_difference": 0.01, "element_count": 1},
        "tolerance": {"status": "derived", "passed": True},
    }
    # When: the smoke policy evaluates the comparison.
    record = evaluate_check_outcome([comparison], SmokePolicy(reference_median=0.0))
    # Then: both the check and its published row retain the reason for the missing line.
    assert (record["outcome"], record["reason"], record["reference_line"]) == (
        "within_tolerance",
        ZERO_REFERENCE_MEDIAN_REASON,
        None,
    )
    bundle = tmp_path / "zero-median"
    profile_id = "diagnostic_network_2_batch1_existing_2a_streams"
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    report["plan_id"] = f"{plan_id}-{profile_id}"
    write_sidecar_check(bundle, report, record)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    monkeypatch.setattr(reference_check, "bound_reference_median", lambda *_: 0.0)

    row = public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))
    output = require_object(row["output_check"], "output check")
    assert (output["outcome"], output["reason_code"], output["tolerance_status"]) == (
        "not_checked",
        ZERO_REFERENCE_MEDIAN_REASON,
        "passed",
    )
    assert validate_public_result(row, root=ROOT) == row


@dataclass(frozen=True, slots=True)
class _ForgedNoThresholdCase:
    record_outcome: str
    record_reason: str
    tolerance: JsonObject
    bound_median: float


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _ForgedNoThresholdCase(
                "not_assessed",
                "no_network_smoke_threshold",
                {
                    "status": "no_evidence",
                    "reason_id": BF16_NONDISCRIMINATING_REASON,
                    "unresolved_requirement_count": 0,
                },
                0.7265625,
            ),
            id="forged-not-assessed-no-smoke-threshold-positive-median",
        ),
        pytest.param(
            _ForgedNoThresholdCase(
                "within_tolerance",
                "no_network_smoke_threshold",
                {"status": "derived", "passed": True},
                0.7265625,
            ),
            id="forged-within-tolerance-no-smoke-threshold-positive-median",
        ),
        pytest.param(
            _ForgedNoThresholdCase(
                "not_assessed",
                "no_network_smoke_threshold",
                {"status": "derived", "passed": True},
                0.0,
            ),
            id="forged-no-smoke-threshold-when-bound-median-is-zero",
        ),
        pytest.param(
            _ForgedNoThresholdCase(
                "outside_tolerance",
                "outside_derived_tolerance_no_smoke_threshold",
                {"status": "derived", "passed": False},
                0.7265625,
            ),
            id="forged-failed-no-smoke-threshold-positive-median",
        ),
    ],
)
def test_should_refuse_forged_no_network_smoke_threshold_when_bound_median_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _ForgedNoThresholdCase,
) -> None:
    # Given: a sidecar check omitting reference_line with a no_network_smoke_threshold reason
    # while the bundle's bound reference answer actually has a known median.
    comparison: JsonObject = {
        "differences": {"maximum_absolute_difference": 0.25, "element_count": 1},
        "tolerance": case.tolerance,
    }
    record = evaluate_check_outcome(
        [comparison], SmokePolicy(benchmark_verdict=True, reference_median=None)
    )
    record["outcome"] = case.record_outcome
    record["reason"] = case.record_reason
    bundle = tmp_path / f"forged-no-threshold-{case.record_outcome}-{case.bound_median}"
    profile_id = "diagnostic_network_2_batch1_existing_2a_streams"
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    report["plan_id"] = f"{plan_id}-{profile_id}"
    write_sidecar_check(bundle, report, record)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    monkeypatch.setattr(reference_check, "bound_reference_median", lambda *_: case.bound_median)

    # When: exporting the forward bundle into a public result row.
    with pytest.raises(
        BenchmarkError, match="no_network_smoke_threshold contradicts an available bound answer"
    ) as caught:
        public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))

    # Then: export fails closed instead of publishing a forged missing-threshold claim.
    assert caught.value.code == "BENCH_PUBLIC_RESULT"
