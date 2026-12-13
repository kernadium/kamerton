"""Bundle extraction, constant parity, and forbidden-phrase guards for public output_check."""

from __future__ import annotations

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
from kamerton_benchmark.forward_session.reference.words import NOT_ASSESSED_AGAINST_TOL001
from kamerton_benchmark.forward_session.reference_record import (
    CHECK_SCHEMA,
    EFFECT,
    check_path,
    result_binding,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
)
from kamerton_benchmark.publication.public_rows import bundle_checks as public_result_bundle_checks
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    PublicResultValues,
    public_forward_result_row,
    public_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    FORWARD_OUTPUT_CHECK_SCOPE,
    OUTPUT_CHECK_DISTINCT_EXAMPLES,
    SMOKE_LIMIT_SHARE,
    SmokeMetrics,
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.validation import validate_public_result
from kamerton_canonical.diagnostics.tolerance_resolution import UNRESOLVED_ENVELOPE_REASON

from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)

_VERSION = (ROOT / "VERSION").read_text(encoding="ascii").strip()
_NETWORK2_MEDIAN = 0.7265625


def smoke_metrics(share: str, *, lower_bound: bool = False) -> SmokeMetrics:
    return SmokeMetrics(
        largest_difference_share_of_median=share,
        limit_share_of_median=SMOKE_LIMIT_SHARE,
        distinct_example_count=OUTPUT_CHECK_DISTINCT_EXAMPLES,
        difference_share_lower_bound=lower_bound,
    )


def write_sidecar_check(bundle: Path, report: JsonObject, fields: JsonObject | None) -> None:
    """Write a real bundle report.json and bound sidecar reference-check.json on disk."""
    bundle.mkdir(parents=True, exist_ok=True)
    report_with_id: JsonObject = {"result_identity": "result-fixture", **report}
    (bundle / "report.json").write_bytes(canonical_json_bytes(report_with_id))
    if fields is None:
        return
    record: JsonObject = {
        "schema": CHECK_SCHEMA,
        "effect": EFFECT,
        "binding": result_binding(bundle),
        "scope": "each timed session's final output, retained after FINISH",
        "tolerance_policy": "TOL-001",
        "reference_answers": [],
        "reference_source": None,
        "weights": None,
        "compared_value_count": 0,
        "rows": None,
        "comparisons": [],
        "outcome": "not_assessed",
        "reason": None,
        "tolerance_status": None,
        "tolerance_reason": None,
        "reference_line": None,
        "error": None,
        **fields,
    }
    check_path(bundle).write_bytes(canonical_json_bytes(record))


def forward_row(
    *,
    profile_id: str = "diagnostic_network_2_batch16384_existing_2a_streams",
    outcome: str | None = None,
    not_run_reason: str | None = None,
    output_check: JsonObject | None = None,
) -> JsonObject:
    measured = outcome is None or outcome == "preview"
    selected_check = output_check or forward_output_check(
        outcome="not_checked",
        reason_code="did_not_run" if outcome == "did_not_run" else "no_reference_check_recorded",
        tolerance_status=None,
    )
    return public_result_row(
        PublicResultValues(
            kamerton_version=_VERSION,
            profile_id=profile_id,
            route_plan_id="cpp-hip-forward-session",
            operation="forward",
            median="230900000" if measured else None,
            spread_range_over_median="0.059" if measured else None,
            repeat_count=8 if measured else 0,
            output_check=selected_check,
            not_run_reason=not_run_reason,
            outcome=outcome,
        ),
        root=ROOT,
    )


def training_row(
    *,
    route_plan_id: str = "cpp-hip-forward-session",
    outcome: str | None = None,
    not_run_reason: str | None = None,
    output_check: JsonObject | None = None,
) -> JsonObject:
    measured = outcome is None or outcome == "preview"
    return public_result_row(
        PublicResultValues(
            kamerton_version=_VERSION,
            profile_id="network_2_batch16384_adamw32",
            route_plan_id=route_plan_id,
            operation="ordinary_train_session_completed_work_v1",
            median="46424442671.5" if measured else None,
            spread_range_over_median="0.01685925" if measured else None,
            repeat_count=8 if measured else 0,
            output_check=output_check or training_output_check(),
            not_run_reason=not_run_reason,
            outcome=outcome,
            unit="ns/training-step",
        ),
        root=ROOT,
    )


def _record_from_comparison(
    diff: float,
    tolerance: JsonObject,
    *,
    median: float | None = _NETWORK2_MEDIAN,
    benchmark_verdict: bool = False,
) -> JsonObject:
    comparison: JsonObject = {
        "differences": {"maximum_absolute_difference": diff, "element_count": 1},
        "tolerance": tolerance,
    }
    return evaluate_check_outcome(
        [comparison],
        SmokePolicy(reference_median=median, benchmark_verdict=benchmark_verdict),
    )


@pytest.mark.parametrize(
    ("profile_id", "record_fields", "expected"),
    [
        pytest.param(
            "diagnostic_network_2_batch1_existing_2a_streams",
            _record_from_comparison(
                0.02325,
                {
                    "status": "no_evidence",
                    "reason_id": BF16_NONDISCRIMINATING_REASON,
                    "unresolved_requirement_count": 0,
                },
            ),
            {
                "outcome": "passed",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": None,
                "largest_difference_share_of_median": "0.032",
                "limit_share_of_median": "0.1",
                "difference_share_lower_bound": False,
                "tolerance_status": "no_evidence",
                "tolerance_reason": BF16_NONDISCRIMINATING_REASON,
                "distinct_example_count": 251,
                "repeatability": None,
            },
            id="batch1-passed-bf16-extent",
        ),
        pytest.param(
            "diagnostic_network_2_batch16384_existing_2a_streams",
            _record_from_comparison(
                0.0406875,
                {
                    "status": "no_evidence",
                    "reason_id": UNTRACED_BATCH_REASON,
                    "unresolved_requirement_count": 0,
                },
            ),
            {
                "outcome": "passed",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": None,
                "largest_difference_share_of_median": "0.056",
                "limit_share_of_median": "0.1",
                "difference_share_lower_bound": False,
                "tolerance_status": "no_evidence",
                "tolerance_reason": UNTRACED_BATCH_REASON,
                "distinct_example_count": 251,
                "repeatability": None,
            },
            id="batch16384-passed-untraced-batch",
        ),
        pytest.param(
            "diagnostic_network_2_batch16384_existing_2a_streams",
            _record_from_comparison(
                0.103171875,
                {
                    "status": "no_evidence",
                    "reason_id": UNTRACED_BATCH_REASON,
                    "unresolved_requirement_count": 0,
                },
            ),
            {
                "outcome": "failed",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": "smoke_line_exceeded",
                "largest_difference_share_of_median": "0.142",
                "limit_share_of_median": "0.1",
                "difference_share_lower_bound": False,
                "tolerance_status": "no_evidence",
                "tolerance_reason": UNTRACED_BATCH_REASON,
                "distinct_example_count": 251,
                "repeatability": None,
            },
            id="batch16384-failed-ten-percent-line",
        ),
        pytest.param(
            "diagnostic_network_2_batch1_existing_2a_streams",
            {"outcome": "outside_tolerance", "reason": "nonfinite_output", "comparisons": []},
            {
                "outcome": "failed",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": "nonfinite_output",
                "largest_difference_share_of_median": None,
                "limit_share_of_median": None,
                "difference_share_lower_bound": False,
                "tolerance_status": None,
                "tolerance_reason": None,
                "distinct_example_count": None,
                "repeatability": None,
            },
            id="failed-nonfinite-output",
        ),
        pytest.param(
            "diagnostic_network_2_batch1_existing_2a_streams",
            _record_from_comparison(
                0.0,
                {
                    "status": "no_evidence",
                    "reason_id": BF16_NONDISCRIMINATING_REASON,
                    "unresolved_requirement_count": 0,
                },
                median=None,
            ),
            {
                "outcome": "not_checked",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": "no_network_smoke_threshold",
                "largest_difference_share_of_median": None,
                "limit_share_of_median": None,
                "difference_share_lower_bound": False,
                "tolerance_status": "no_evidence",
                "tolerance_reason": BF16_NONDISCRIMINATING_REASON,
                "distinct_example_count": None,
                "repeatability": None,
            },
            id="not-checked-no-network-smoke-threshold",
        ),
        pytest.param(
            "diagnostic_network_2_batch1_existing_2a_streams",
            _record_from_comparison(0.0, {"status": "derived", "passed": True}, median=None),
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
            id="derived-pass-without-251-example-median",
        ),
        pytest.param(
            "diagnostic_network_2_batch1_existing_2a_streams",
            _record_from_comparison(
                0.0,
                {
                    "status": "no_evidence",
                    "reason_id": UNRESOLVED_ENVELOPE_REASON,
                    "unresolved_requirement_count": 1,
                },
                median=None,
            ),
            {
                "outcome": "not_checked",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": "tolerance_no_evidence",
                "largest_difference_share_of_median": None,
                "limit_share_of_median": None,
                "difference_share_lower_bound": False,
                "tolerance_status": "no_evidence",
                "tolerance_reason": UNRESOLVED_ENVELOPE_REASON,
                "distinct_example_count": None,
                "repeatability": None,
            },
            id="not-checked-tolerance-no-evidence",
        ),
        pytest.param(
            "diagnostic_network_2_batch1_existing_2a_streams",
            None,
            {
                "outcome": "not_checked",
                "scope": FORWARD_OUTPUT_CHECK_SCOPE,
                "reason_code": "no_reference_check_recorded",
                "largest_difference_share_of_median": None,
                "limit_share_of_median": None,
                "difference_share_lower_bound": False,
                "tolerance_status": None,
                "tolerance_reason": None,
                "distinct_example_count": None,
                "repeatability": None,
            },
            id="not-checked-absent-record",
        ),
    ],
)
def test_should_extract_forward_output_check_when_sidecar_record_is_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile_id: str,
    record_fields: JsonObject | None,
    expected: JsonObject,
) -> None:
    # Given: a verified Network 2 forward bundle with a real bound sidecar check file on disk.
    bundle = tmp_path / "bundle"
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    report["plan_id"] = f"{plan_id}-{profile_id}"
    write_sidecar_check(bundle, report, record_fields)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    expected_median = (
        None
        if record_fields is None or record_fields.get("reference_line") is None
        else _NETWORK2_MEDIAN
    )
    monkeypatch.setattr(reference_check, "bound_reference_median", lambda *_: expected_median)
    # When: projecting the forward bundle into a closed public result row (no mock of check loader).
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))
    # Then: output_check matches the exact literal expected object and validates.
    assert Decimal("0.0406875") / Decimal(str(_NETWORK2_MEDIAN)) == Decimal("0.056")
    assert row["output_check"] == expected
    assert validate_public_result(row, root=ROOT) == row


@pytest.mark.parametrize(
    ("mutated_fields", "expected_pattern"),
    [
        pytest.param(
            {
                "outcome": "within_tolerance",
                "reason": NOT_ASSESSED_AGAINST_TOL001,
                "tolerance_status": "no_evidence",
                "tolerance_reason": BF16_NONDISCRIMINATING_REASON,
                "reference_line": None,
                "comparisons": [
                    {
                        "differences": {"maximum_absolute_difference": 0.02, "element_count": 1},
                        "tolerance": {
                            "status": "no_evidence",
                            "reason_id": BF16_NONDISCRIMINATING_REASON,
                            "unresolved_requirement_count": 0,
                        },
                    }
                ],
            },
            "unavailable for 10% output check",
            id="within-tolerance-no-evidence-without-line",
        ),
        pytest.param(
            {
                "outcome": "within_tolerance",
                "reason": None,
                "tolerance_status": "passed",
                "tolerance_reason": None,
                "reference_line": None,
                "comparisons": [
                    {
                        "differences": {"maximum_absolute_difference": 0.02, "element_count": 1},
                        "tolerance": {"status": "derived", "passed": False},
                    }
                ],
            },
            "contradicts recorded comparisons",
            id="tampered-tolerance-status",
        ),
        pytest.param(
            {
                "outcome": "within_tolerance",
                "reason": NOT_ASSESSED_AGAINST_TOL001,
                "tolerance_status": "no_evidence",
                "tolerance_reason": BF16_NONDISCRIMINATING_REASON,
                "reference_line": {
                    "reference_median_magnitude": "0.7265625",
                    "largest_difference_share_of_median": "0.2",
                    "limit_share_of_median": "0.1",
                    "difference_share_lower_bound": False,
                    "distinct_example_count": 251,
                    "exceeded": False,
                },
                "comparisons": [
                    {
                        "differences": {"maximum_absolute_difference": 0.145, "element_count": 1},
                        "tolerance": {
                            "status": "no_evidence",
                            "reason_id": BF16_NONDISCRIMINATING_REASON,
                            "unresolved_requirement_count": 0,
                        },
                    }
                ],
            },
            "exceeded flag contradicts difference share",
            id="tampered-reference-line-exceeded",
        ),
        pytest.param(
            {
                "outcome": "within_tolerance",
                "reason": NOT_ASSESSED_AGAINST_TOL001,
                "tolerance_status": "no_evidence",
                "tolerance_reason": UNTRACED_BATCH_REASON,
                "reference_line": {
                    "reference_median_magnitude": "0.7265625",
                    "largest_difference_share_of_median": "0.01",
                    "limit_share_of_median": "0.1",
                    "difference_share_lower_bound": False,
                    "distinct_example_count": 251,
                    "exceeded": False,
                },
                "comparisons": [
                    {
                        "differences": {
                            "maximum_absolute_difference": 0.0406875,
                            "element_count": 1,
                        },
                        "tolerance": {
                            "status": "no_evidence",
                            "reason_id": UNTRACED_BATCH_REASON,
                            "unresolved_requirement_count": 0,
                        },
                    }
                ],
            },
            "reference_line contradicts maximum difference and bound answer median",
            id="tampered-reference-line-share-value",
        ),
        pytest.param(
            {
                "outcome": "within_tolerance",
                "reason": NOT_ASSESSED_AGAINST_TOL001,
                "tolerance_status": "no_evidence",
                "tolerance_reason": UNTRACED_BATCH_REASON,
                "reference_line": evaluate_reference_line(0.103171875, 1.5).as_dict(),
                "comparisons": [
                    {
                        "differences": {
                            "maximum_absolute_difference": 0.103171875,
                            "element_count": 1,
                        },
                        "tolerance": {
                            "status": "no_evidence",
                            "reason_id": UNTRACED_BATCH_REASON,
                            "unresolved_requirement_count": 0,
                        },
                    }
                ],
            },
            "reference_line contradicts maximum difference and bound answer median",
            id="tampered-reference-line-concealed-failure",
        ),
    ],
)
def test_should_refuse_tampered_or_incomplete_reference_record_when_extracting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutated_fields: JsonObject,
    expected_pattern: str,
) -> None:
    # Given: a bound sidecar reference-check file carrying one planted contradiction.
    bundle = tmp_path / "bundle-bad"
    _plan_id, _profile, _raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    write_sidecar_check(bundle, report, mutated_fields)
    monkeypatch.setattr(reference_check, "bound_reference_median", lambda *_: _NETWORK2_MEDIAN)
    # When: extracting output_check from the real bundle on disk.
    with pytest.raises(BenchmarkError, match=expected_pattern) as caught:
        public_result_bundle_checks.forward_output_check_from_bundle(ROOT, bundle)
    # Then: extraction fails closed with BENCH_PUBLIC_RESULT.
    assert caught.value.code == "BENCH_PUBLIC_RESULT"
