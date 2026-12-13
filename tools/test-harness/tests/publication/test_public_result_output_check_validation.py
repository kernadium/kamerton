"""Fail-closed schema validation refusals for public result output_check fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import reference_check
from kamerton_benchmark.forward_session.distinct_examples import DISTINCT_EXAMPLE_COUNT
from kamerton_benchmark.forward_session.reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
    UNTRACED_BATCH_REASON,
)
from kamerton_benchmark.forward_session.reference.line_judge import (
    SmokePolicy,
    evaluate_check_outcome,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    FORWARD_OUTPUT_CHECK_SCOPE,
    OUTPUT_CHECK_DISTINCT_EXAMPLES,
    REPEATABILITY_FULL_STATE,
    REPEATABILITY_WEIGHTS_ONLY,
    SMOKE_LIMIT_SHARE,
    SmokeMetrics,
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

_MATCHED_FULL: JsonObject = {
    "status": "matched",
    "scope": REPEATABILITY_FULL_STATE,
    "repeat_count": 8,
}


def _baseline_forward_check(outcome: str = "preview") -> JsonObject:
    return forward_output_check(
        outcome="not_checked",
        reason_code="did_not_run" if outcome == "did_not_run" else "no_reference_check_recorded",
        tolerance_status=None,
    )


def _mutated_forward(output_check: JsonObject, *, outcome: str = "preview") -> JsonObject:
    row = forward_row(
        outcome=outcome,
        not_run_reason="no_run" if outcome == "did_not_run" else None,
        output_check=_baseline_forward_check(outcome),
    )
    row["output_check"] = output_check
    return row


def _mutated_training(
    output_check: JsonObject,
    *,
    route_plan_id: str = "cpp-hip-forward-session",
    outcome: str = "preview",
) -> JsonObject:
    row = training_row(
        route_plan_id=route_plan_id,
        outcome=outcome,
        not_run_reason="no_run" if outcome == "did_not_run" else None,
        output_check=training_output_check(),
    )
    row["output_check"] = output_check
    return row


@pytest.mark.parametrize(
    ("mutated_row", "expected_code", "expected_pattern"),
    [
        pytest.param(
            {key: value for key, value in forward_row().items() if key != "output_check"},
            "BENCH_SCHEMA_FIELDS",
            r"public result fields differ; missing=\['output_check'\]",
            id="missing-output-check",
        ),
        pytest.param(
            _mutated_forward({**_baseline_forward_check(), "extra": "bad"}),
            "BENCH_SCHEMA_FIELDS",
            r"public output check fields differ; missing=\[\], unknown=\['extra'\]",
            id="unknown-output-check-key",
        ),
        pytest.param(
            _mutated_training(
                training_output_check(repeatability={**_MATCHED_FULL, "extra": "no"})
            ),
            "BENCH_SCHEMA_FIELDS",
            r"output check repeatability fields differ; missing=\[\], unknown=\['extra'\]",
            id="unknown-repeatability-key",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed",
                    metrics=smoke_metrics("0.15"),
                    tolerance_status="no_evidence",
                    tolerance_reason=BF16_NONDISCRIMINATING_REASON,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "passed output check difference share exceeds limit",
            id="passed-share-above-limit",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed",
                    tolerance_status="no_evidence",
                    tolerance_reason=BF16_NONDISCRIMINATING_REASON,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "output check metrics are required for this outcome",
            id="passed-no-evidence-missing-metrics",
        ),
        pytest.param(
            _mutated_forward(forward_output_check(outcome="passed", tolerance_status="passed")),
            "BENCH_PUBLIC_RESULT",
            "output check metrics are required for this outcome",
            id="passed-derived-missing-ten-percent-metrics",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed",
                    metrics=SmokeMetrics("0.05", "0.2", 251, False),
                    tolerance_status="no_evidence",
                    tolerance_reason=BF16_NONDISCRIMINATING_REASON,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "output check limit share must be 0.1",
            id="passed-wrong-limit",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed",
                    metrics=SmokeMetrics("0.05", "0.1", 1, False),
                    tolerance_status="no_evidence",
                    tolerance_reason=BF16_NONDISCRIMINATING_REASON,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "output check distinct_example_count must be 251",
            id="passed-single-example-count",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="failed",
                    reason_code="smoke_line_exceeded",
                    metrics=smoke_metrics("0.05"),
                    tolerance_status="no_evidence",
                    tolerance_reason=UNTRACED_BATCH_REASON,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "smoke_line_exceeded output check difference share must exceed limit",
            id="failed-smoke-share-within-limit",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="failed",
                    reason_code="nonfinite_output",
                    metrics=smoke_metrics("0.2"),
                    tolerance_status=None,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "nonfinite_output check cannot carry finite metrics",
            id="nonfinite-with-metrics",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="not_checked",
                    reason_code="no_reference_answer_for_this_plan",
                    metrics=smoke_metrics("0.03"),
                    tolerance_status=None,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "not_checked output check cannot carry comparison metrics",
            id="not-checked-with-metrics",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="not_checked",
                    reason_code="tolerance_no_evidence",
                    tolerance_status=None,
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "tolerance_no_evidence output check requires tolerance_reason",
            id="tolerance-no-evidence-without-reason",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed",
                    metrics=smoke_metrics("0.03"),
                    tolerance_status="no_evidence",
                    tolerance_reason=BF16_NONDISCRIMINATING_REASON,
                ),
                outcome="did_not_run",
            ),
            "BENCH_PUBLIC_RESULT",
            "did_not_run forward row cannot claim an output check verdict",
            id="did-not-run-claims-passed",
        ),
        pytest.param(
            _mutated_forward({**_baseline_forward_check(), "repeatability": _MATCHED_FULL}),
            "BENCH_PUBLIC_RESULT",
            "forward repeatability scope differs from route",
            id="forward-with-training-repeatability-scope",
        ),
        pytest.param(
            _mutated_forward({**_baseline_forward_check(), "scope": "every_step"}),
            "BENCH_PUBLIC_RESULT",
            "forward output check scope is invalid",
            id="forward-invalid-scope",
        ),
        pytest.param(
            _mutated_training({**training_output_check(), "outcome": "passed"}),
            "BENCH_PUBLIC_RESULT",
            "training output check must stay not_checked",
            id="training-claims-passed",
        ),
        pytest.param(
            _mutated_training(
                training_output_check(repeatability=_MATCHED_FULL),
                route_plan_id="pytorch_rocm_bf16",
            ),
            "BENCH_PUBLIC_RESULT",
            "training repeatability scope differs from route",
            id="pytorch-claims-full-state",
        ),
        pytest.param(
            _mutated_training(
                training_output_check(
                    repeatability={**_MATCHED_FULL, "scope": REPEATABILITY_WEIGHTS_ONLY}
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "training repeatability scope differs from route",
            id="ranked-claims-weights-only",
        ),
        pytest.param(
            _mutated_training(
                training_output_check(repeatability={**_MATCHED_FULL, "repeat_count": 1})
            ),
            "BENCH_PUBLIC_RESULT",
            "training repeatability repeat_count must be at least 2",
            id="training-repeat-count-one",
        ),
        pytest.param(
            _mutated_training(
                training_output_check(repeatability={**_MATCHED_FULL, "repeat_count": 9})
            ),
            "BENCH_PUBLIC_RESULT",
            "training repeatability repeat_count exceeds measured repeat_count",
            id="training-repeat-count-exceeds-measured",
        ),
        pytest.param(
            _mutated_training(
                training_output_check(repeatability=_MATCHED_FULL), outcome="did_not_run"
            ),
            "BENCH_PUBLIC_RESULT",
            "did_not_run training row cannot carry repeatability evidence",
            id="did-not-run-training-with-repeatability",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed", metrics=smoke_metrics("0.01"), tolerance_status=None
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "passed output check requires explicit tolerance_status",
            id="passed-without-tolerance-status",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed", metrics=smoke_metrics("0.01"), tolerance_status="failed"
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "passed output check requires explicit tolerance_status",
            id="passed-with-failed-tolerance-status",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="passed",
                    metrics=smoke_metrics("0.01", lower_bound=True),
                    tolerance_status="passed",
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "difference_share_lower_bound requires a failed check",
            id="passed-with-lower-bound-flag",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="not_checked",
                    reason_code="no_network_smoke_threshold",
                    tolerance_status="failed",
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "not_checked output check cannot claim a failed tolerance verdict",
            id="not-checked-with-failed-tolerance",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="not_checked",
                    reason_code="no_reference_answer_for_this_plan",
                    tolerance_status="passed",
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "not_checked output check can carry passed tolerance only with "
            "a missing 10% reference line",
            id="not-checked-non-smoke-reason-with-passed-tolerance",
        ),
        pytest.param(
            _mutated_forward(
                forward_output_check(
                    outcome="failed",
                    reason_code="outside_derived_tolerance_no_smoke_threshold",
                    metrics=smoke_metrics("0.01"),
                    tolerance_status="failed",
                )
            ),
            "BENCH_PUBLIC_RESULT",
            "outside_derived_tolerance_no_smoke_threshold cannot carry comparison metrics",
            id="failed-no-smoke-threshold-with-metrics",
        ),
    ],
)
def test_should_reject_invalid_output_check_shapes_when_validated(
    mutated_row: JsonObject, expected_code: str, expected_pattern: str
) -> None:
    # Given: a public result row carrying one invalid, missing, or contradictory output_check.
    # When: the closed public validator validates the mutated row.
    # Then: validation fails closed with the exact expected BenchmarkError code and message.
    with pytest.raises(BenchmarkError, match=expected_pattern) as caught:
        validate_public_result(mutated_row, root=ROOT)
    assert caught.value.code == expected_code


def test_should_preserve_failed_derived_tolerance_inside_ten_percent_line_when_exported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a derived TOL-001 failure (passed=False) at 1.0% of the 251-example median (within
    # the 10% line) judged by the single authoritative evaluate_check_outcome path.
    comparison: JsonObject = {
        "differences": {"maximum_absolute_difference": 0.007265625, "element_count": 1},
        "tolerance": {"status": "derived", "passed": False},
    }
    outcome_fields = evaluate_check_outcome(
        [comparison], SmokePolicy(benchmark_verdict=True, reference_median=0.7265625)
    )
    assert (outcome_fields["outcome"], outcome_fields["reason"], outcome_fields["status"]) == (
        "outside_tolerance",
        "outside_derived_tolerance",
        "failed",
    )
    bundle = tmp_path / "derived-fail-bundle"
    profile_id = "diagnostic_network_2_batch1_existing_2a_streams"
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    report["plan_id"] = f"{plan_id}-{profile_id}"
    write_sidecar_check(bundle, report, outcome_fields)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    monkeypatch.setattr(reference_check, "bound_reference_median", lambda *_: 0.7265625)
    # When: exporting the verified forward bundle into a closed public result row.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))
    # Then: measured speed stays preview-visible while output_check reports derived failure + 1%.
    assert row["outcome"] == "preview"
    assert require_object(row["measurements"], "measurements")["median"] is not None
    assert row["output_check"] == {
        "outcome": "failed",
        "scope": FORWARD_OUTPUT_CHECK_SCOPE,
        "reason_code": "outside_derived_tolerance",
        "largest_difference_share_of_median": "0.01",
        "limit_share_of_median": "0.1",
        "difference_share_lower_bound": False,
        "tolerance_status": "failed",
        "tolerance_reason": None,
        "distinct_example_count": 251,
        "repeatability": None,
    }
    assert validate_public_result(row, root=ROOT) == row


def test_should_match_canonical_constants_when_output_check_schema_loads() -> None:
    # Given: the bundle schema fixes the distinct-example count and smoke-line limit.
    schema = json.loads(
        (ROOT / "benchmarks/schemas/cell-artifact-manifest.schema.json").read_text(encoding="utf-8")
    )
    reference_line = schema["$defs"]["correctnessBundleRecord"]["properties"]["reference_line"][
        "oneOf"
    ][1]["properties"]
    # When: the public output check declares its comparison size and smoke limit.
    observed_examples = OUTPUT_CHECK_DISTINCT_EXAMPLES
    observed_limit = SMOKE_LIMIT_SHARE
    # Then: publication matches both the schema constants and the distinct-example count.
    assert observed_examples == reference_line["distinct_example_count"]["const"]
    assert observed_examples == DISTINCT_EXAMPLE_COUNT
    assert observed_limit == reference_line["limit_share_of_median"]["const"]
