"""End-to-end both-sides contract tests for MEAS-001 keep-the-time and retry rules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from forward_session.test_report import _observations as _full_forward_observations
from kamerton_benchmark.forward_session.report import derive_forward_session_report
from kamerton_benchmark.forward_session.time_budget import TimeBudget
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array, require_object
from kamerton_benchmark.machine.measurement_fitness import (
    MACHINE_STATE_CHECK_CAUSES,
    format_machine_state_check_causes,
    ordered_machine_state_check_failures,
)
from kamerton_benchmark.machine.measurement_memory import (
    MEMORY_RUN_FAILURE_CAUSES,
    memory_run_failure_code,
)
from kamerton_benchmark.publication.assessment import assess_documents
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.prior_attempt import public_prior_attempt_cause
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_MACHINE_STATE_CHECK_FAILED,
    LABEL_MEMORY_RUN_FAILED,
    LABEL_PARTIAL,
    PARTIAL_ESTIMATE_NOTE,
    validate_public_result,
)
from kamerton_benchmark.results.point_retries import (
    RETRY_TRIGGER_CRASH,
    RETRY_TRIGGER_HANG_LIMIT,
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
    classify_retry_trigger,
)
from kamerton_benchmark.time_budget.later_start_stop import (
    LATER_START_CRASHED_REASON,
    LATER_START_HUNG_REASON,
    LATER_START_OOM_REASON,
    classify_later_start_error,
    verify_later_start_stop_metadata,
)
from publication.test_public_result_bundle_export import ROOT, _install_bundle_fixture
from publication.test_public_result_method_labels import (
    _ForwardFixtureSpec,
    _multi_start_forward_bundle,
)

_EXPECTED_MEMORY_RUN_CAUSE_COUNT = 10
_EXPECTED_LIST_C: tuple[tuple[str, str], ...] = (
    ("fitness_cpu_busy_exceeded", "host CPU busy exceeded the limit"),
    ("fitness_cpu_busy_unassessable", "host CPU busy could not be measured"),
    ("fitness_busy_percent_exceeded", "GPU busy exceeded the limit"),
    ("fitness_busy_percent_unassessable", "GPU busy could not be measured"),
    ("fitness_competing_accelerator_processes_exceeded", "other GPU programs were running"),
    (
        "fitness_competing_accelerator_processes_unassessable",
        "other GPU programs could not be counted",
    ),
    ("fitness_load_exceeded", "host load average exceeded the limit"),
    ("fitness_load_unassessable", "host load average could not be measured"),
    ("fitness_battery", "machine was not on mains power"),
    ("fitness_mains_unassessable", "mains power could not be measured"),
    ("fitness_power_profile_changed", "power profile differed from the recorded one"),
    ("fitness_power_profile_unassessable", "power profile could not be measured"),
    (
        "fitness_in_window_power_unassessable",
        "power state could not be measured during timing",
    ),
    (
        "fitness_in_window_mains_not_online_or_unassessable",
        "mains power was lost or could not be measured during timing",
    ),
    (
        "fitness_in_window_power_profile_changed_or_unassessable",
        "power profile changed or could not be measured during timing",
    ),
)


@dataclass(frozen=True, slots=True)
class _ExportCase:
    name: str
    reason: str
    spec: _ForwardFixtureSpec | None = None
    raw_extra: JsonObject | None = None
    allow_failed_checks: bool = False


def _export_forward_with_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _ExportCase,
) -> JsonObject:
    bundle = tmp_path / case.name
    plan_id, profile, raw, report = _multi_start_forward_bundle(case.spec or _ForwardFixtureSpec())
    if case.spec is not None and case.spec.outcome == "scored_outside_plan_limits":
        report["precision"] = None
    report["reason"] = case.reason
    if case.raw_extra:
        raw.update(case.raw_extra)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    return public_forward_result_row(
        ForwardResultRequest(
            ROOT, profile, plan_id, bundle, allow_failed_checks=case.allow_failed_checks
        )
    )


def test_should_keep_time_retry_and_name_exact_cause_when_any_machine_state_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: all 15 reviewed machine-state failure codes in list C canonical order.
    assert tuple(MACHINE_STATE_CHECK_CAUSES.items()) == _EXPECTED_LIST_C
    # When: exporting, formatting causes, retrying, and projecting prior_attempt for every code.
    for index, (code, expected_phrase) in enumerate(_EXPECTED_LIST_C):
        bare = code.removeprefix("fitness_")
        reason = f"inference_numerics_not_verified; {code}"
        row = _export_forward_with_reason(tmp_path, monkeypatch, _ExportCase(f"ms-{index}", reason))
        measurements = require_object(row["measurements"], "measurements")
        prior_cause = public_prior_attempt_cause(
            RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED, {"attempt_number": 1, "reason": reason}
        )
        # Then: time stays with the closed label, exact cause text, and retry eligibility.
        assert row["outcome"] == "preview"
        assert measurements["labels"] == [LABEL_MACHINE_STATE_CHECK_FAILED]
        assert measurements["machine_state_failures"] == [code]
        assert format_machine_state_check_causes([code]) == expected_phrase
        assert prior_cause == expected_phrase
        assert (
            classify_retry_trigger({"reason": reason}) == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
        )
        assert (
            classify_retry_trigger(None, error_code="BENCH_MEAS_FITNESS", error_message=bare)
            == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
        )


def test_should_order_causes_canonically_when_multiple_machine_state_checks_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: multiple simultaneous machine-state failures recorded in reverse order, plus all 15.
    reversed_reason = (
        "inference_numerics_not_verified; "
        "fitness_in_window_power_profile_changed_or_unassessable; "
        "fitness_battery; fitness_cpu_busy_exceeded"
    )
    expected_codes = [
        "fitness_cpu_busy_exceeded",
        "fitness_battery",
        "fitness_in_window_power_profile_changed_or_unassessable",
    ]
    expected_text = (
        "host CPU busy exceeded the limit; "
        "machine was not on mains power; "
        "power profile changed or could not be measured during timing"
    )
    # When: exporting the multi-failure row, checking prior_attempt cause, and testing all 15.
    row = _export_forward_with_reason(
        tmp_path, monkeypatch, _ExportCase("ms-multi", reversed_reason)
    )
    measurements = require_object(row["measurements"], "measurements")
    prior_cause = public_prior_attempt_cause(
        RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED, {"attempt_number": 1, "reason": reversed_reason}
    )
    all_fifteen_cause = format_machine_state_check_causes(
        [code for code, _phrase in reversed(_EXPECTED_LIST_C)]
    )
    assert all_fifteen_cause is not None
    all_fifteen_row = {
        **row,
        "prior_attempt": {
            "retry_trigger": RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
            "cause": all_fifteen_cause,
        },
    }
    validate_public_result(all_fifteen_row, root=ROOT)
    # Then: both label details and prior_attempt name causes in list C order joined by "; ",
    # while an out-of-order machine_state_failures list is refused by validation.
    assert measurements["machine_state_failures"] == expected_codes
    assert format_machine_state_check_causes(expected_codes) == expected_text
    assert prior_cause == expected_text
    assert ordered_machine_state_check_failures(list(reversed(expected_codes))) == tuple(
        expected_codes
    )
    bad_row = {
        **row,
        "measurements": {**measurements, "machine_state_failures": list(reversed(expected_codes))},
    }
    with pytest.raises(BenchmarkError, match="canonical order"):
        validate_public_result(bad_row, root=ROOT)


@pytest.mark.parametrize(
    "integrity_code",
    [
        pytest.param("fitness_lock_identity_invalid", id="lock-identity-invalid"),
        pytest.param("fitness_lock_identity_changed", id="lock-identity-changed"),
        pytest.param("fitness_gpu_applicability_changed", id="gpu-applicability-changed"),
        pytest.param("fitness_gpu_device_changed", id="gpu-device-changed"),
    ],
)
def test_should_refuse_and_never_retry_when_integrity_checks_fail_even_with_machine_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, integrity_code: str
) -> None:
    # Given: each excluded integrity check, alone and coexisting with an eligible host failure.
    alone = f"inference_numerics_not_verified; {integrity_code}"
    coexisting = f"inference_numerics_not_verified; fitness_cpu_busy_exceeded; {integrity_code}"
    # When: attempting default preview export, allow_failed_checks export, and retry classification.
    with pytest.raises(BenchmarkError) as refusal_alone:
        _export_forward_with_reason(
            tmp_path, monkeypatch, _ExportCase(f"int-a-{integrity_code}", alone)
        )
    with pytest.raises(BenchmarkError) as refusal_coexist:
        _export_forward_with_reason(
            tmp_path, monkeypatch, _ExportCase(f"int-c-{integrity_code}", coexisting)
        )
    unusable = _export_forward_with_reason(
        tmp_path,
        monkeypatch,
        _ExportCase(f"int-u-{integrity_code}", coexisting, allow_failed_checks=True),
    )
    # Then: integrity failures stay refused with no time and receive no second attempt.
    assert refusal_alone.value.code == "BENCH_PUBLICATION_INELIGIBLE"
    assert refusal_coexist.value.code == "BENCH_PUBLICATION_INELIGIBLE"
    assert unusable["outcome"] == "ran_unusable"
    assert "median" not in require_object(unusable["measurements"], "m")
    assert classify_retry_trigger({"reason": alone}) is None
    assert classify_retry_trigger({"reason": coexisting}) is None


def test_should_keep_time_without_retry_when_separate_untimed_memory_run_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a timed forward bundle whose separate untimed memory run failed with OOM.
    reason = "inference_numerics_not_verified; untimed_memory_run_failed"
    raw_extra: JsonObject = {
        "memory_run": {
            "status": "failed",
            "error": {"code": "BENCH_ENGINE_OUT_OF_MEMORY", "message": "allocation failed"},
        }
    }
    # When: exporting the forward row, formatting it, and classifying retries.
    row = _export_forward_with_reason(
        tmp_path, monkeypatch, _ExportCase("mem-fail", reason, raw_extra=raw_extra)
    )
    measurements = require_object(row["measurements"], "measurements")
    # Then: time stays under the memory-run-failed label with its cause, and no retry is granted.
    assert row["outcome"] == "preview"
    assert measurements["labels"] == [LABEL_MEMORY_RUN_FAILED]
    assert measurements["memory_run_failure"] == "BENCH_ENGINE_OUT_OF_MEMORY"
    assert len(MEMORY_RUN_FAILURE_CAUSES) == _EXPECTED_MEMORY_RUN_CAUSE_COUNT
    assert MEMORY_RUN_FAILURE_CAUSES["BENCH_ENGINE_OUT_OF_MEMORY"] == "engine ran out of memory"
    assert (
        MEMORY_RUN_FAILURE_CAUSES["BENCH_ENGINE_OUTPUT"]
        == "engine output exceeded the capture limit"
    )
    assert classify_retry_trigger({"reason": reason}) is None
    missing_detail = {
        **row,
        "measurements": {
            key: value for key, value in measurements.items() if key != "memory_run_failure"
        },
    }
    with pytest.raises(BenchmarkError, match="memory_run_failure"):
        validate_public_result(missing_detail, root=ROOT)


def test_should_withhold_time_when_memory_run_fails_with_unlisted_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a forward bundle whose separate memory run recorded an unlisted identity/file error.
    reason = "inference_numerics_not_verified; untimed_memory_run_failed"
    unlisted_memory_run: JsonObject = {
        "status": "failed",
        "step_count": 1,
        "memory": {"status": "unknown", "reason": "invocation_not_started"},
        "error": {"code": "BENCH_PROVENANCE", "message": "provenance mismatch"},
    }
    full_raw = _full_forward_observations()
    full_raw["requested_execution"] = {"target_id": "cpu"}
    require_object(full_raw["binding"], "binding")["route"] = {"target_id": "cpu"}
    full_raw["memory_run"] = unlisted_memory_run
    # When: checking the closed failure-code lookup, report derivation, and preview export.
    derived = derive_forward_session_report(full_raw, "TEST_ONLY", (), policy_root=None)
    with pytest.raises(BenchmarkError) as refusal:
        _export_forward_with_reason(
            tmp_path,
            monkeypatch,
            _ExportCase(
                "mem-unlisted-refuse", reason, raw_extra={"memory_run": unlisted_memory_run}
            ),
        )
    unusable = _export_forward_with_reason(
        tmp_path,
        monkeypatch,
        _ExportCase(
            "mem-unlisted-allow",
            reason,
            raw_extra={"memory_run": unlisted_memory_run},
            allow_failed_checks=True,
        ),
    )
    # Then: unlisted codes keep no time (report not_measured, export refused or ran_unusable).
    assert memory_run_failure_code(full_raw) is None
    assert derived["inference_speed"] == {
        "status": "not_measured",
        "reason": "memory_observation_not_established",
    }
    assert refusal.value.code == "BENCH_PUBLICATION_INELIGIBLE"
    assert unusable["outcome"] == "ran_unusable"
    assert "median" not in require_object(unusable["measurements"], "measurements")


@pytest.mark.parametrize(
    ("limit_reason", "expected_retry"),
    [
        pytest.param(LATER_START_CRASHED_REASON, RETRY_TRIGGER_CRASH, id="later-start-crashed"),
        pytest.param(LATER_START_HUNG_REASON, RETRY_TRIGGER_HANG_LIMIT, id="later-start-hung"),
        pytest.param(LATER_START_OOM_REASON, None, id="later-start-oom"),
    ],
)
def test_should_export_partial_points_with_stop_limit_and_retry_when_later_start_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit_reason: str,
    expected_retry: str | None,
) -> None:
    # Given: a partial forward point stopped on start 2 by crash, hang, or OOM.
    spec = _ForwardFixtureSpec(
        outcome="scored_outside_plan_limits",
        limit_reason=limit_reason,
        interval_durations=((10_000_000_000, 10_050_000_000, 10_100_000_000),),
    )
    reason = (
        f"inference_numerics_not_verified; scored_outside_plan_limits; "
        f"limit_{limit_reason}; measured_intervals_3_of_9"
    )
    # When: exporting the partial row and evaluating retry policy.
    row = _export_forward_with_reason(
        tmp_path, monkeypatch, _ExportCase(f"partial-{limit_reason}", reason, spec=spec)
    )
    measurements = require_object(row["measurements"], "measurements")
    note = require_object(measurements["check_note"], "note")
    retry = classify_retry_trigger(
        {
            "reason": reason,
            "forward_session": {
                "outcome": "scored_outside_plan_limits",
                "limit_reason": limit_reason,
            },
        }
    )
    # Then: earlier intervals stay as partial (3 of 9 intervals) with exact stop limit and retry.
    assert row["outcome"] == "preview"
    assert measurements["labels"] == [LABEL_PARTIAL]
    assert note["code"] == PARTIAL_ESTIMATE_NOTE
    assert note["stop_limit"] == limit_reason
    assert retry == expected_retry


def test_should_classify_narrow_clause9_errors_when_later_start_fails() -> None:
    # Given: narrow Clause-9 crash/hang/OOM errors vs excluded protocol, framing, IO, report errors.
    sig_crash = BenchmarkError("BENCH_ENGINE_EXIT", "signal", exit_status=-11)
    exit1_crash = BenchmarkError(
        "BENCH_SESSION_ENGINE_EXIT", "exit 1", exit_status=1, has_valid_failed_report=False
    )
    hang = BenchmarkError("BENCH_SESSION_TIMEOUT", "timeout")
    oom = BenchmarkError("BENCH_ENGINE_OUT_OF_MEMORY", "oom")
    excluded = (
        BenchmarkError("BENCH_SESSION_PROTOCOL", "bad wire"),
        BenchmarkError("BENCH_SESSION_FRAME", "bad frame"),
        BenchmarkError("BENCH_SESSION_IO", "pipe closed", exit_status=-11),
        BenchmarkError("BENCH_ENGINE_OUTPUT", "output cap"),
        BenchmarkError(
            "BENCH_ENGINE_EXIT", "valid failure", exit_status=1, has_valid_failed_report=True
        ),
        BenchmarkError("BENCH_ENGINE_EXIT", "exit 2", exit_status=2),
    )
    # When: classifying each error and checking replay metadata enforcement.
    # Then: only narrow Clause-9 errors qualify for partial points; others return None.
    assert classify_later_start_error(sig_crash) == (
        LATER_START_CRASHED_REASON,
        "BENCH_ENGINE_EXIT",
    )
    assert classify_later_start_error(exit1_crash) == (
        LATER_START_CRASHED_REASON,
        "BENCH_SESSION_ENGINE_EXIT",
    )
    assert classify_later_start_error(hang) == (LATER_START_HUNG_REASON, "BENCH_SESSION_TIMEOUT")
    assert classify_later_start_error(oom) == (LATER_START_OOM_REASON, "BENCH_ENGINE_OUT_OF_MEMORY")
    for err in excluded:
        assert classify_later_start_error(err) is None
    budget = TimeBudget.from_parameters(
        {
            "sampling": {
                "interval_count": 9,
                "interval_schedule": [3, 3, 3],
                "stable_last": 3,
                "stable_ratio_max": "1.10",
                "starts_per_point": 3,
            },
            "session_time_budget": {
                "change": None,
                "warm_round_target_ns": 500_000_000,
                "warm_minimum_ns": 2_000_000_000,
                "warm_maximum_ns": 30_000_000_000,
                "min_warm_rounds": 6,
                "warm_time_cap_seconds": 600,
                "target_duration_ns": 10_000_000_000,
                "scored_run_budget_seconds": 600,
                "load_compile_budget_seconds": 600,
                "point_wall_time_limit_seconds": 5400,
                "evidence_file_limit": 4096,
                "evidence_byte_limit": 134_217_728,
                "slowdown_ratio_max": "1.10",
            },
        }
    )
    bad_meta: JsonObject = {
        "outcome": "scored_outside_plan_limits",
        "limit_reason": LATER_START_CRASHED_REASON,
        "intervals": [{}],
        "later_start_stop": {
            "stage": "score",
            "ordinal": 1,
            "sample_id": "sample-1",
            "reason": LATER_START_CRASHED_REASON,
            "error_code": "BENCH_SESSION_PROTOCOL",
            "artifact_files": [],
        },
    }
    with pytest.raises(BenchmarkError, match="reason or code differs"):
        verify_later_start_stop_metadata(bad_meta, budget)


def test_should_withhold_time_when_check_is_uncovered_and_keep_non_repeatable_forward_unfailed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an uncovered check failure, and a mismatched forward report for assess_documents.
    uncovered_reason = "inference_numerics_not_verified; unexpected_uncovered_check_failure"
    # When: exporting the uncovered check with/without allow_failed_checks and checking PUB-13.
    with pytest.raises(BenchmarkError) as refusal:
        _export_forward_with_reason(
            tmp_path, monkeypatch, _ExportCase("uncov-refuse", uncovered_reason)
        )
    unusable = _export_forward_with_reason(
        tmp_path,
        monkeypatch,
        _ExportCase("uncov-allow", uncovered_reason, allow_failed_checks=True),
    )
    _plan, _prof, raw, report = _multi_start_forward_bundle()
    report["repeatability"] = {"status": "mismatched", "cohorts": []}
    current: JsonObject = require_object(raw["decision_digests"], "digests")
    non_rep_assess = assess_documents(raw, report, current, forward_declared_repeatable=False)
    decl_rep_assess = assess_documents(raw, report, current, forward_declared_repeatable=True)
    pub13_non = next(
        criterion
        for criterion in require_array(non_rep_assess["criteria"], "criteria")
        if isinstance(criterion, dict) and criterion["id"] == "PUB-13"
    )
    pub13_decl = next(
        criterion
        for criterion in require_array(decl_rep_assess["criteria"], "criteria")
        if isinstance(criterion, dict) and criterion["id"] == "PUB-13"
    )
    # Then: uncovered checks show no time; PUB-13 fails only when repeatability is declared.
    assert refusal.value.code == "BENCH_PUBLICATION_INELIGIBLE"
    assert unusable["outcome"] == "ran_unusable"
    assert "median" not in require_object(unusable["measurements"], "m")
    assert require_object(unusable["measurements"], "m")["reason_code"] == "failed_checks"
    assert isinstance(pub13_non, dict) and pub13_non["status"] == "no_evidence"
    assert isinstance(pub13_decl, dict) and pub13_decl["status"] == "failed"
