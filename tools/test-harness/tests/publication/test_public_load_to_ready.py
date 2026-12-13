"""Producer-shaped bundle-to-public-row projection tests for launch-to-READY durations."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.public_rows.bundle_measurements import (
    BundleMeasurementProjection,
    project_forward_measurements,
    project_training_measurements,
)
from kamerton_benchmark.publication.public_rows.checks import PreviewEligibility
from kamerton_benchmark.publication.public_rows.export import PublicResultValues, public_result_row
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.wall_observation import (
    SESSION_LOAD_BASIS,
    observe_wall,
    session_load_report,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_VERSION = (REPOSITORY_ROOT / "VERSION").read_text(encoding="ascii").strip()
_OK_ELIGIBILITY = PreviewEligibility(
    failed_reason=None, check_note=None, labels=(), budget_seconds=None
)
_UNCHECKED_FWD = forward_output_check(
    outcome="not_checked",
    reason_code="no_reference_answer_for_this_plan",
    tolerance_status=None,
)


def _producer_sample(stage: str, ordinal: int, duration_ns: int | None) -> JsonObject:
    sample: JsonObject = {
        "sample_id": f"{stage}-{ordinal}",
        "request_id": f"req-{stage}-{ordinal}",
        "stage": stage,
        "ordinal": ordinal,
    }
    if duration_ns is not None:
        sample["load_to_ready"] = observe_wall(1_000, 1_000 + duration_ns, SESSION_LOAD_BASIS)
    return sample


def _stub_train_times(_report: JsonObject) -> JsonObject:
    return {
        "median_step_ns": "4000000000",
        "step_estimates_ns": ["4000000000"] * 9,
        "spread": {"range_over_median": "0.03"},
    }


def _build_public_row(
    projected: BundleMeasurementProjection,
    *,
    training: bool,
) -> JsonObject:
    return public_result_row(
        PublicResultValues(
            kamerton_version=_VERSION,
            profile_id=(
                "network_2_batch16384_adamw32"
                if training
                else "diagnostic_network_2_batch1_existing_2a_streams"
            ),
            route_plan_id="cpp-hip-forward-session",
            operation="ordinary_train_session_completed_work_v1" if training else "forward",
            median=projected.median,
            spread_range_over_median=projected.spread_range_over_median,
            repeat_count=projected.repeat_count,
            not_run_reason=projected.not_run_reason,
            outcome=projected.outcome,
            unit="ns/training-step" if training else "ns/forward",
            budget_seconds=projected.budget_seconds,
            output_check=training_output_check() if training else _UNCHECKED_FWD,
            load_to_ready_ns=projected.load_to_ready_ns,
            load_to_ready_stage=projected.load_to_ready_stage,
        ),
        root=REPOSITORY_ROOT,
    )


def test_should_project_score_stage_loads_when_normal_runs_have_calibration() -> None:
    # Given: real producer-shaped session_load_report payloads with calibration (90 ms),
    # three score starts (100, 110, 105 ms), and a correctness sample (80 ms).
    fwd_samples: list[JsonValue] = [
        _producer_sample("calibration", 0, 90_000_000),
        _producer_sample("score", 0, 100_000_000),
        _producer_sample("score", 1, 110_000_000),
        _producer_sample("score", 2, 105_000_000),
        _producer_sample("correctness", 0, 80_000_000),
    ]
    fwd_report: JsonObject = {
        "inference_speed": {"status": "observed", "median_ns": "5000000"},
        "precision": {"range_over_median": "0.02"},
        "interval_estimates_ns_per_forward": ["5000000"] * 9,
        **session_load_report(fwd_samples),
    }
    # When: projecting forward and training measurements and building public result rows.
    fwd_projected = project_forward_measurements(fwd_report, _OK_ELIGIBILITY)
    # Then: score-stage loads project while calibration and correctness timings are excluded.
    assert fwd_projected.load_to_ready_ns == ("100000000", "110000000", "105000000")
    assert fwd_projected.load_to_ready_stage == "score"
    fwd_row = _build_public_row(fwd_projected, training=False)
    assert require_array(
        require_object(fwd_row["measurements"], "m")["load_to_ready_ns"], "loads"
    ) == ["100000000", "110000000", "105000000"]
    assert require_object(fwd_row["measurements"], "m")["load_to_ready_stage"] == "score"

    train_samples: list[JsonValue] = [
        _producer_sample("calibration", 0, 180_000_000),
        _producer_sample("score", 0, 200_000_000),
        _producer_sample("score", 1, 210_000_000),
        _producer_sample("score", 2, 205_000_000),
        _producer_sample("correctness", 0, 170_000_000),
    ]
    train_report: JsonObject = {**session_load_report(train_samples)}
    train_projected = project_training_measurements(
        train_report, _OK_ELIGIBILITY, extract_step_times=_stub_train_times
    )
    assert train_projected.load_to_ready_ns == ("200000000", "210000000", "205000000")
    train_row = _build_public_row(train_projected, training=True)
    assert require_array(
        require_object(train_row["measurements"], "m")["load_to_ready_ns"], "loads"
    ) == ["200000000", "210000000", "205000000"]


def test_should_allow_calibration_fallback_when_single_start_slow_forward_runs() -> None:
    # Given: a true single-start slow forward report where calibration itself carried the single
    # timed pass and intervals is empty, vs a normal preview report missing score loads.
    cal_only_load = session_load_report([_producer_sample("calibration", 0, 250_000_000)])
    slow_report: JsonObject = {
        "inference_speed": {"status": "observed", "median_ns": "650000000000"},
        "precision": {"range_over_median": "0"},
        "interval_estimates_ns_per_forward": ["650000000000"],
        "forward_session": {
            "intervals": [],
            "calibration": {
                "sample": {
                    "session_time_budget": {
                        "stage": "calibration",
                        "measured_duration_ns": 650_000_000_000,
                        "measured_intervals_ns": [650_000_000_000],
                    }
                }
            },
        },
        **cal_only_load,
    }
    # When: projecting slow single-start, normal calibration-only, and unrecorded-score reports.
    slow_projected = project_forward_measurements(slow_report, _OK_ELIGIBILITY)
    # Then: only the true single-start slow forward falls back to calibration load_to_ready_ns.
    assert slow_projected.load_to_ready_ns == ("250000000",)
    assert slow_projected.load_to_ready_stage == "calibration"

    # Non-single-start preview report with only calibration load MUST NOT substitute calibration.
    not_single_start: JsonObject = {
        "inference_speed": {"status": "observed", "median_ns": "5000000"},
        "precision": {"range_over_median": "0.02"},
        "interval_estimates_ns_per_forward": ["5000000"] * 9,
        **cal_only_load,
    }
    assert project_forward_measurements(not_single_start, _OK_ELIGIBILITY).load_to_ready_ns is None

    # Normal preview report whose score entries lack READY MUST NOT fall back to calibration.
    score_unrecorded: JsonObject = {
        "inference_speed": {"status": "observed", "median_ns": "5000000"},
        "precision": {"range_over_median": "0.02"},
        "interval_estimates_ns_per_forward": ["5000000"] * 9,
        **session_load_report(
            [
                _producer_sample("calibration", 0, 90_000_000),
                _producer_sample("score", 0, None),
            ]
        ),
    }
    assert project_forward_measurements(score_unrecorded, _OK_ELIGIBILITY).load_to_ready_ns is None


def test_should_preserve_observed_ready_only_when_unusable_rows_reached_ready() -> None:
    # Given: READY-then-failure reports (forward and training, both checks failure and budget
    # exhaustion) plus never-reached-READY reports.
    failed_checks = PreviewEligibility(
        failed_reason="failed_checks", check_note=None, labels=(), budget_seconds=None
    )
    budget_exhausted = PreviewEligibility(
        failed_reason=DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
        check_note=None,
        labels=(),
        budget_seconds=600,
    )
    # Score start 0 reached READY (100 ms), score start 1 crashed before READY (not_recorded).
    partial_ready_report: JsonObject = {
        **session_load_report(
            [
                _producer_sample("calibration", 0, 90_000_000),
                _producer_sample("score", 0, 100_000_000),
                _producer_sample("score", 1, None),
            ]
        )
    }
    # When: projecting partial-READY, calibration-READY, and never-READY unusable reports.
    fwd_unusable = project_forward_measurements(partial_ready_report, failed_checks)
    # Then: observed READY timings persist on unusable rows while missing READY stays absent.
    assert fwd_unusable.outcome == "ran_unusable"
    assert fwd_unusable.load_to_ready_ns == ("100000000",)
    assert fwd_unusable.load_to_ready_stage == "score"
    fwd_row = _build_public_row(fwd_unusable, training=False)
    assert require_object(fwd_row["measurements"], "m") == {
        "reason_code": "failed_checks",
        "load_to_ready_ns": ["100000000"],
        "load_to_ready_stage": "score",
    }

    # Calibration reached READY (90 ms) and exhausted the budget before any score start began.
    cal_failed_report: JsonObject = {
        **session_load_report([_producer_sample("calibration", 0, 90_000_000)])
    }
    train_budget_unusable = project_training_measurements(
        cal_failed_report, budget_exhausted, extract_step_times=_stub_train_times
    )
    assert train_budget_unusable.outcome == "ran_unusable"
    assert train_budget_unusable.load_to_ready_ns == ("90000000",)
    assert train_budget_unusable.load_to_ready_stage == "calibration"
    train_row = _build_public_row(train_budget_unusable, training=True)
    assert require_object(train_row["measurements"], "m") == {
        "reason_code": DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
        "budget_seconds": 600,
        "load_to_ready_ns": ["90000000"],
        "load_to_ready_stage": "calibration",
    }

    # Never reached READY -> load_to_ready_ns MUST remain absent (never inferred or zero).
    never_ready_report: JsonObject = {
        **session_load_report([_producer_sample("calibration", 0, None)])
    }
    for training, projected in (
        (False, project_forward_measurements(never_ready_report, failed_checks)),
        (
            True,
            project_training_measurements(
                never_ready_report, failed_checks, extract_step_times=_stub_train_times
            ),
        ),
    ):
        assert projected.load_to_ready_ns is None
        row = _build_public_row(projected, training=training)
        assert "load_to_ready_ns" not in require_object(row["measurements"], "m")


def test_should_refuse_invalid_ready_rows_when_did_not_run_or_stage_unpaired() -> None:
    # Given: did_not_run with READY, and preview/ran_unusable rows missing stage or timing pair.
    # When: building public_result_row for did_not_run READY and unpaired stage/timing inputs.
    # Then: BenchmarkError is raised for did_not_run READY and every unpaired combination.
    with pytest.raises(BenchmarkError):
        public_result_row(
            PublicResultValues(
                kamerton_version=_VERSION,
                profile_id="diagnostic_network_2_batch1_existing_2a_streams",
                route_plan_id="cpp-hip-forward-session",
                operation="forward",
                median=None,
                spread_range_over_median=None,
                repeat_count=0,
                not_run_reason="out_of_memory",
                outcome="did_not_run",
                output_check=forward_output_check(
                    outcome="not_checked", reason_code="did_not_run", tolerance_status=None
                ),
                load_to_ready_ns=("100000000",),
                load_to_ready_stage="score",
            ),
            root=REPOSITORY_ROOT,
        )
    for missing_stage_values in (
        PublicResultValues(
            kamerton_version=_VERSION,
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            route_plan_id="cpp-hip-forward-session",
            operation="forward",
            median="5000000",
            spread_range_over_median="0.02",
            repeat_count=9,
            outcome="preview",
            output_check=_UNCHECKED_FWD,
            load_to_ready_ns=("100000000",),
            load_to_ready_stage=None,
        ),
        PublicResultValues(
            kamerton_version=_VERSION,
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            route_plan_id="cpp-hip-forward-session",
            operation="forward",
            median=None,
            spread_range_over_median=None,
            repeat_count=0,
            not_run_reason="failed_checks",
            outcome="ran_unusable",
            output_check=_UNCHECKED_FWD,
            load_to_ready_ns=("100000000",),
            load_to_ready_stage=None,
        ),
        PublicResultValues(
            kamerton_version=_VERSION,
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            route_plan_id="cpp-hip-forward-session",
            operation="forward",
            median="5000000",
            spread_range_over_median="0.02",
            repeat_count=9,
            outcome="preview",
            output_check=_UNCHECKED_FWD,
            load_to_ready_ns=None,
            load_to_ready_stage="score",
        ),
    ):
        with pytest.raises(BenchmarkError, match="must pair together"):
            public_result_row(missing_stage_values, root=REPOSITORY_ROOT)
