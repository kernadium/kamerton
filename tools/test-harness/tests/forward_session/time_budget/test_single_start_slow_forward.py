"""Single-start forward rule when one forward pass exceeds the forward scored-time limit."""

from __future__ import annotations

import copy
from contextlib import closing
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import synthetic_fitness
from benchmark_source_support import committed_synthetic_source_identity
from kamerton_benchmark.forward_session.parameters import session_observations
from kamerton_benchmark.forward_session.reference_record import read_session_outputs
from kamerton_benchmark.forward_session.time_budget import (
    SESSION_FORWARD_SAFETY_BOUND,
    Exchange,
    SessionPlan,
    TimeBudget,
    is_single_start_slow_forward,
)
from kamerton_benchmark.forward_session.time_budget_replay import _verify_selection
from kamerton_benchmark.forward_session.time_budget_session import (
    SessionLimits,
    derive_session_record,
    policy_step,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.preview.preview_caveats import report_caveats
from kamerton_benchmark.publication.assessment import assess_result_bundle
from kamerton_benchmark.publication.public_rows.bundle_measurements import (
    project_forward_measurements,
)
from kamerton_benchmark.publication.public_rows.checks import check_preview_eligibility
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    LABEL_PARTIAL,
    PARTIAL_ESTIMATE_NOTE,
)
from kamerton_benchmark.results.point_retries import classify_retry_trigger
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.store import FileStore
from meas_policy_test_support import STANDARD_FORWARD_TIME_BUDGET, STANDARD_SAMPLING
from supervision.test_benchmark_processor_use import producer_windows

from ..session_repo_support import ForwardTimingFixture, forward_session_repository

_NS = 1_000_000_000
_SCORED_LIMIT_NS = 600 * _NS
_PLANNED_INTERVALS = 9
_SINGLE_START_PASS_COUNT = 2


def _standard_forward_budget() -> TimeBudget:
    params: JsonObject = {
        "sampling": dict(STANDARD_SAMPLING),
        "session_time_budget": {**STANDARD_FORWARD_TIME_BUDGET, "change": None},
    }
    return TimeBudget.from_parameters(params)


def test_should_run_one_timed_pass_when_first_forward_exceeds_600s_budget() -> None:
    # Given: standard 600 s forward budget and calibration SessionPlan.
    budget = _standard_forward_budget()
    plan = SessionPlan("calibration", budget)
    limits = SessionLimits(SESSION_FORWARD_SAFETY_BOUND, 0)
    # When: evaluating a 600 s boundary pass versus a pass strictly above 600 s.
    at_limit = [Exchange("ramp", 1, _SCORED_LIMIT_NS)]
    # Then: single-start slow mode does NOT trigger; calibration ends normally so scored starts run.
    assert is_single_start_slow_forward(at_limit, budget) is False
    assert policy_step(plan, at_limit, limits) == "policy_complete"
    at_limit_rec = derive_session_record(
        plan, at_limit, ("policy_complete", False, None), (limits.allowance, 1_000)
    )
    assert at_limit_rec["warm_end"] == "warm_time_cap"
    assert at_limit_rec["measured_duration_ns"] is None
    assert at_limit_rec["calibrated_work_count"] == 1
    # Case 2: first single-forward pass takes 600 s + 1 ns (strictly above 600 s).
    over_limit = [Exchange("ramp", 1, _SCORED_LIMIT_NS + 1)]
    # Expect: that pass is the single warm-up pass, and ONE timed pass runs in the same start.
    assert is_single_start_slow_forward(over_limit, budget) is True
    assert policy_step(plan, over_limit, limits) == ("measured", 1)
    # And: after the single timed pass finishes (even if faster than 600 s), calibration completes.
    finished = [*over_limit, Exchange("measured", 1, 550 * _NS)]
    assert policy_step(plan, finished, limits) == "policy_complete"
    record = derive_session_record(
        plan, finished, ("policy_complete", False, None), (limits.allowance, 1_000)
    )
    assert record["warm_end"] == "scored_run_budget_seconds"
    assert record["calibrated_work_count"] == 1
    assert record["measured_work_count"] == 1
    assert record["measured_duration_ns"] == 550 * _NS
    assert record["measured_intervals_ns"] == [550 * _NS]
    assert record["completed_total_work"] == _SINGLE_START_PASS_COUNT
    # And: stopping before the timed pass (0 measured intervals) leaves calibrated_work_count None.
    stopped_early = derive_session_record(
        plan, over_limit, ("retained_evidence", False, None), (limits.allowance, 1_000)
    )
    assert stopped_early["calibrated_work_count"] is None
    assert stopped_early["measured_duration_ns"] is None
    assert stopped_early["measured_intervals_ns"] == []


@pytest.mark.parametrize(
    ("case_id", "pass_sleeps_s"),
    [
        pytest.param("both-over", (1.05, 1.05), id="both-passes-over-budget"),
        pytest.param("timed-faster", (1.05, 0.35), id="warm-over-budget-timed-pass-faster"),
    ],
)
def test_should_export_partial_single_start_when_first_forward_exceeds_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    pass_sleeps_s: tuple[float, ...],
) -> None:
    # Given: a real supervised fake-engine forward repository with a 1 s scored-run budget and
    # a first forward pass taking > 1 s (general across any engine, never engine-name hardcoded).
    fake = forward_session_repository(
        tmp_path / f"slow-{case_id}",
        timing=ForwardTimingFixture(
            budget_overrides={
                "scored_run_budget_seconds": 1,
                "warm_time_cap_seconds": 2,
                "point_wall_time_limit_seconds": 60,
            },
            pass_sleeps_s=pass_sleeps_s,
        ),
    )
    monkeypatch.setattr(runtime_identity, "source_identity", committed_synthetic_source_identity)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
    monkeypatch.setattr(
        measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
    )
    # When: executing the real queued forward benchmark job and replaying/assessing the bundle.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(fake.root, fake.plan),
            expected_revision=0,
            client_request_id="slow-fwd-add",
        )
        run_result = run_queued_job(fake.root, store)
    bundle = (
        fake.root
        / "build/benchmark"
        / str(require_array(run_result["result_bundles"], "bundles")[0])
    )
    verify_result_bundle(bundle)
    raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
    report = load_json(bundle / "report.json", "report", canonical=True, document_kind="report")
    metadata = require_object(raw["forward_session"], "forward_session")
    # Then: exactly 1 start total ran (calibration only, zero scored starts), with 1 warm-up pass
    # + 1 timed pass + FINISH answer check, marked partial (1 of 9 intervals).
    assert len(session_observations(metadata)) == 1
    assert metadata["intervals"] == []
    assert metadata["scored_set_started"] is False
    assert metadata["outcome"] == "scored_outside_plan_limits"
    assert metadata["limit_reason"] == "scored_run_budget_seconds"
    cal_sample = require_object(
        require_object(metadata["calibration"], "calibration")["sample"], "sample"
    )
    cal_rec = require_object(cal_sample["session_time_budget"], "calibration record")
    runs = [require_object(run_item, "run") for run_item in require_array(cal_rec["runs"], "runs")]
    assert [run_item["phase"] for run_item in runs] == ["ramp", "measured"]
    assert [run_item["work_count"] for run_item in runs] == [1, 1]
    assert cal_rec["completed_total_work"] == _SINGLE_START_PASS_COUNT
    assert cal_rec["warm_end"] == "scored_run_budget_seconds"
    # Answer check sees the single start's retained final output from FINISH.
    assert (
        len(read_session_outputs(bundle, require_array(report["scored_observations"], "obs"))) == 1
    )
    _assert_single_start_partial_projection(bundle, fake.root, raw, report)
    _assert_replay_tampering_refused(raw, metadata)


def _assert_single_start_partial_projection(
    bundle: Path, root: Path, raw: JsonObject, report: JsonObject
) -> None:
    speed = require_object(report["inference_speed"], "inference_speed")
    assert speed["status"] == "observed"
    assert len(require_array(report["interval_estimates_ns_per_forward"], "estimates")) == 1
    reason_tokens = set(str(report["reason"]).split("; "))
    assert "warmup_unsettled" not in reason_tokens
    assert "warmup_cut_by_time_cap" not in reason_tokens
    assert "measured_intervals_1_of_9" in reason_tokens
    assert classify_retry_trigger(report) is None
    assert report["warm_not_stable_sessions"] == 0
    assert not any("did not settle" in caveat for caveat in report_caveats(report))
    assessment = assess_result_bundle(bundle, root)
    eligibility = check_preview_eligibility(assessment, raw, report, "forward")
    assert eligibility.labels == (LABEL_PARTIAL,)
    assert eligibility.check_note == {
        "code": PARTIAL_ESTIMATE_NOTE,
        "completed_intervals": 1,
        "planned_intervals": _PLANNED_INTERVALS,
        "stop_limit": "scored_run_budget_seconds",
        "budget_seconds": 1,
    }
    projected = project_forward_measurements(report, eligibility)
    assert projected.outcome == "preview"
    assert projected.repeat_count == 1
    assert projected.median == speed["median_ns"]
    assert projected.minimum is None and projected.maximum is None
    assert projected.spread_range_over_median is None
    assert projected.labels == (LABEL_PARTIAL,)
    assert projected.load_to_ready_ns is not None and len(projected.load_to_ready_ns) == 1


def _assert_replay_tampering_refused(raw: JsonObject, metadata: JsonObject) -> None:
    budget = TimeBudget.from_parameters(require_object(raw["measurement_parameters"], "params"))
    tampered_fast = copy.deepcopy(metadata)
    tampered_cal = require_object(
        require_object(tampered_fast["calibration"], "cal")["sample"], "sample"
    )
    tampered_runs = require_array(
        require_object(tampered_cal["session_time_budget"], "rec")["runs"], "runs"
    )
    require_object(tampered_runs[0], "first")["duration_ns"] = budget.scored_run_budget_ns
    with pytest.raises(BenchmarkError) as fast_err:
        _verify_selection(tampered_fast, budget, 4, elapsed_ns=3 * _NS)
    assert fast_err.value.code == "BENCH_SESSION_REPLAY"
    tampered_started = copy.deepcopy(metadata)
    tampered_started["scored_set_started"] = True
    with pytest.raises(BenchmarkError) as started_err:
        _verify_selection(tampered_started, budget, 4, elapsed_ns=3 * _NS)
    assert started_err.value.code == "BENCH_SESSION_REPLAY"
