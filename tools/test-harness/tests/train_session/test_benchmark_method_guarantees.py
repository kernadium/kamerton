"""End-to-end checks for warm-up notes, default retries, outer wall caps, and repeat."""

from __future__ import annotations

import copy
import time
from contextlib import closing
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import synthetic_fitness
from benchmark_source_support import committed_synthetic_source_identity
from forward_session.session_repo_support import forward_session_repository
from kamerton_benchmark.forward_session import time_budget as fwd_time_budget
from kamerton_benchmark.forward_session import time_budget_collection as fwd_collection
from kamerton_benchmark.forward_session import time_budget_session as fwd_time_budget_session
from kamerton_benchmark.forward_session.time_budget_replay import verify_time_budget_metadata
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_NOT_STEADY,
    LABEL_PARTIAL,
    LABEL_WARMUP_DID_NOT_SETTLE,
    PARTIAL_ESTIMATE_NOTE,
    WARMUP_NOT_ASSESSED_NOTE,
)
from kamerton_benchmark.results.busy_retries import MACHINE_BUSY
from kamerton_benchmark.results.point_retries import classify_retry_trigger
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.time_budget.time_budget_core import (
    POINT_WALL_TIME_LIMIT_REASON,
    WARM_END_REPLAYED_CALIBRATION,
)
from kamerton_benchmark.train_session import collection as train_collection
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.report import derive_train_session_report
from meas_policy_test_support import (
    FAST_FORWARD_TIME_BUDGET,
    install_synthetic_meas_policy,
)
from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)
from supervision.test_benchmark_processor_use import producer_windows

from train_session.test_benchmark_method_end_to_end import _stabilize_collected_env
from train_session.test_train_session_end_to_end import (
    _fast_train_parameters,
    _run_collector_point,
)
from train_session.test_train_session_report import _synthetic_session_start
from train_session.train_session_projection_support import export_training_bundle_row

_export_real_training_row = export_training_bundle_row

_REPORT_SCHEMA = "kamerton.benchmark-measurement-report/v1"
_EXPECTED_STARTS = 3
_EXPECTED_INTERVALS = 9
_SHORT_WALL_CAP_SECONDS = 2


def _end_forward_warm_up_when_window_fills(monkeypatch: pytest.MonkeyPatch) -> None:
    """End every forward warm-up as stable once the stability window is filled.

    Each forward start decides its own warm-up length from timing (MEAS-001 clause 10), so on a
    busy machine one start can warm one round longer, complete more work and fall into its own
    cohort. Cases about equal-work starts fix the length at the window. Replay re-decides in this
    process, so the warm-up end and the settling round use the same rule.
    """

    def window_filled(durations_ns: list[int], stable_last: int, _ratio_max: str) -> bool:
        return len(durations_ns) >= stable_last

    def stable_when_filled(
        rounds_ns: list[int], _warm_time_ns: int, budget: fwd_time_budget.TimeBudget
    ) -> str | None:
        return "stable" if len(rounds_ns) >= budget.stable_last else None

    monkeypatch.setattr(fwd_time_budget, "warm_stop", stable_when_filled)
    monkeypatch.setattr(fwd_time_budget_session, "warm_stop", stable_when_filled)
    monkeypatch.setattr(fwd_time_budget, "warmup_is_stable", window_filled)


def test_should_omit_unsettled_label_when_replayed_training_starts_are_settled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real settled training session whose scored starts write replayed_calibration_count.
    params = _fast_train_parameters()
    require_object(params["sampling"], "sampling")["stable_ratio_max"] = "1.50"
    budget = require_object(params["session_time_budget"], "budget")
    budget["warm_round_target_ns"] = 10_000_000
    budget["warm_minimum_ns"] = 20_000_000
    budget["warm_maximum_ns"] = 400_000_000
    budget["target_duration_ns"] = 10_000_000
    bundle, raw = _run_collector_point(tmp_path, step_delay_s=0.015, parameters=params)
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    _stabilize_collected_env(metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    # When: exporting both the clean settled row and an unsteady-spread copy through preview checks.
    clean_row = _export_real_training_row(monkeypatch, bundle, raw, report)
    unsteady = copy.deepcopy(report)
    unsteady["precision"] = {
        "rule": {"maximum_ratio": "0.10", "metric": "range_over_median"},
        "satisfies_precision_rule": False,
        "all_estimates_positive": True,
        "range_over_median": "0.250000",
    }
    unsteady["reason"] = (
        "training_numerics_not_verified; precision_not_satisfied; "
        "range_over_median_0.250000_above_maximum_ratio_0.10; scored_unqualified"
    )
    unsteady_row = _export_real_training_row(monkeypatch, bundle, raw, unsteady)
    # Then: settled replayed starts stay clean and never trigger a spurious warm-up unsettled label.
    for entry in require_array(metadata["intervals"], "intervals"):
        rec = require_object(
            require_object(require_object(entry, "i")["sample"], "s")["session_time_budget"], "rec"
        )
        assert rec["warm_end"] == WARM_END_REPLAYED_CALIBRATION
        assert rec["warm_stable"] is True
    assert "labels" not in require_object(clean_row["measurements"], "measurements")
    unsteady_labels = list(
        require_array(require_object(unsteady_row["measurements"], "m")["labels"], "labels")
    )
    assert unsteady_labels == [LABEL_NOT_STEADY]


def test_should_match_slow_single_step_note_when_real_training_session_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a live fake training worker whose single step exceeds a 1-second warm_maximum_ns.
    params = _fast_train_parameters()
    budget = require_object(params["session_time_budget"], "budget")
    budget["warm_round_target_ns"] = 100_000_000
    budget["warm_minimum_ns"] = 200_000_000
    budget["warm_maximum_ns"] = 1_000_000_000
    budget["min_warm_rounds"] = 1
    budget["target_duration_ns"] = 500_000_000
    # When: running the real training collector, replay, report derivation, and public row export.
    bundle, raw = _run_collector_point(tmp_path, step_delay_s=1.02, parameters=params)
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    _stabilize_collected_env(metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    row = _export_real_training_row(monkeypatch, bundle, raw, report)
    # Then: every real scored start carries replayed_calibration_count and matches the slow note.
    for entry in require_array(metadata["intervals"], "intervals"):
        rec = require_object(
            require_object(require_object(entry, "i")["sample"], "s")["session_time_budget"], "rec"
        )
        assert rec["warm_end"] == WARM_END_REPLAYED_CALIBRATION
        assert rec["slow_single_step_mode"] is True
    measurements = require_object(row["measurements"], "measurements")
    note = require_object(measurements["check_note"], "check_note")
    assert note == {
        "code": WARMUP_NOT_ASSESSED_NOTE,
        "warm_threshold_seconds": 1,
        "discarded_warm_steps": 1,
    }
    assert list(require_array(measurements["labels"], "labels")) == [LABEL_WARMUP_DID_NOT_SETTLE]


def test_should_stop_training_point_at_outer_wall_limit_with_partial_and_no_retry_when_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real training point with a 2-second outer wall limit that completes start 0 first.
    params = _fast_train_parameters()
    budget = require_object(params["session_time_budget"], "budget")
    budget["warm_round_target_ns"] = 1_000_000
    budget["warm_minimum_ns"] = 2_000_000
    budget["warm_maximum_ns"] = 20_000_000
    budget["min_warm_rounds"] = 1
    budget["target_duration_ns"] = 2_000_000
    budget["scored_run_budget_seconds"] = _SHORT_WALL_CAP_SECONDS
    budget["point_wall_time_limit_seconds"] = _SHORT_WALL_CAP_SECONDS
    original_perf = time.perf_counter_ns
    clock_offset = {"ns": 0}

    def shifted_clock() -> int:
        return original_perf() + clock_offset["ns"]

    orig_observe = train_collection.TrainSessionCollector._observe

    def observe_with_wall_advance(
        self: train_collection.TrainSessionCollector, stage: str, ordinal: int, counts: JsonObject
    ) -> JsonObject | None:
        result = orig_observe(self, stage, ordinal, counts)
        if stage == "score" and ordinal == 0 and result is not None:
            clock_offset["ns"] += 3_000_000_000
        return result

    monkeypatch.setattr(time, "perf_counter_ns", shifted_clock)
    monkeypatch.setattr(
        train_collection.TrainSessionCollector, "_observe", observe_with_wall_advance
    )
    # When: running the training collector so start 0 finishes and outer wall cap stops start 1.
    bundle, raw = _run_collector_point(tmp_path, step_delay_s=0.005, parameters=params)
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    _stabilize_collected_env(metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    row = _export_real_training_row(monkeypatch, bundle, raw, report)
    # Then: partial intervals are kept, replay rejects forged short wall time, and retry is blocked.
    assert metadata["limit_reason"] == POINT_WALL_TIME_LIMIT_REASON
    assert metadata["outcome"] == "scored_outside_plan_limits"
    measurements = require_object(row["measurements"], "measurements")
    note = require_object(measurements["check_note"], "check_note")
    assert note["code"] == PARTIAL_ESTIMATE_NOTE
    assert note["stop_limit"] == POINT_WALL_TIME_LIMIT_REASON
    assert note["budget_seconds"] == _SHORT_WALL_CAP_SECONDS
    assert LABEL_PARTIAL in require_array(measurements["labels"], "labels")
    mixed = copy.deepcopy(report)
    mixed["reason"] = f"fitness_cpu_busy_exceeded; {report['reason']}"
    assert classify_retry_trigger(mixed, error_code=MACHINE_BUSY) is None
    forged = copy.deepcopy(raw)
    forged_meta = require_object(forged["train_session"], "train_session")
    forged_meta["completed_ns"] = int(str(forged_meta["started_ns"])) + 100
    with pytest.raises(BenchmarkError, match="point wall-time limit contradicts"):
        verify_train_session_metadata(bundle, forged)


def test_should_match_forward_repeatability_end_to_end_when_normal_forward_point_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a live supervised fake forward-session repository running a real 3x3 schedule whose
    # starts all warm for exactly the stability window, so every start completes equal work.
    fake = forward_session_repository(tmp_path / "fwd-repeat")
    _end_forward_warm_up_when_window_fills(monkeypatch)
    monkeypatch.setattr(runtime_identity, "source_identity", committed_synthetic_source_identity)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
    monkeypatch.setattr(
        measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
    )
    # When: running the real queued forward job end-to-end through replay, report, and export.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="fwd-repeat"
        )
        result = run_queued_job(fake.root, store)
    bundle = fake.root / "build/benchmark" / str(require_array(result["result_bundles"], "b")[0])
    raw = load_json(bundle / "raw.json", "raw", canonical=True)
    report = load_json(bundle / "report.json", "report", canonical=True)
    profile = load_json(bundle / "profile.json", "profile", canonical=True)
    verify_time_budget_metadata(bundle, raw, profile)
    # Then: normal forward point ends matched with cohort >= 2 and exports a 9-interval preview row.
    repeatability = require_object(report["repeatability"], "repeatability")
    assert repeatability["status"] == "matched"
    assert "repeatability_not_assessed" not in str(report["reason"])
    cohorts = require_array(repeatability["cohorts"], "cohorts")
    assert len(cohorts) == 1
    assert len(require_array(require_object(cohorts[0], "cohort")["execution_ids"], "ids")) == (
        _EXPECTED_STARTS
    )
    plan_id, profile_id, pub_raw, pub_report = _controlled_bundle_documents(
        root=ROOT, training=False
    )
    pub_raw["measurement_parameters"] = raw["measurement_parameters"]
    pub_raw["forward_session"] = raw["forward_session"]
    pub_report.update(
        {
            "measurement_parameters": raw["measurement_parameters"],
            "forward_session": raw["forward_session"],
            "inference_speed": report["inference_speed"],
            "interval_estimates_ns_per_forward": report["interval_estimates_ns_per_forward"],
            "precision": report["precision"],
            "scaling_check": report["scaling_check"],
            "repeatability": repeatability,
            "start_schedule_summary": report["start_schedule_summary"],
            "reason": str(report["reason"]),
        }
    )
    _install_bundle_fixture(monkeypatch, bundle, pub_raw, pub_report)
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))
    assert row["outcome"] == "preview"
    assert require_object(row["measurements"], "m")["repeat_count"] == _EXPECTED_INTERVALS


def test_should_stop_forward_point_at_outer_wall_limit_with_partial_and_no_retry_when_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real forward point whose MEAS-001 budget sets a 2-second outer wall-time limit.
    capped_fake = forward_session_repository(tmp_path / "fwd-wall-cap")
    short_budget = dict(FAST_FORWARD_TIME_BUDGET)
    short_budget["scored_run_budget_seconds"] = 2
    short_budget["point_wall_time_limit_seconds"] = 2
    _normative, meas_sha = install_synthetic_meas_policy(
        capped_fake.root, forward_budget=short_budget
    )
    plan_doc = load_json(capped_fake.plan, "plan")
    params = require_object(plan_doc["measurement_parameters"], "parameters")
    plan_budget = require_object(params["session_time_budget"], "budget")
    plan_budget["scored_run_budget_seconds"] = 2
    plan_budget["point_wall_time_limit_seconds"] = 2
    require_object(plan_doc["decision_digests"], "digests")["MEAS-001"] = meas_sha
    capped_fake.plan.write_bytes(canonical_json_bytes(plan_doc))
    monkeypatch.setattr(runtime_identity, "source_identity", committed_synthetic_source_identity)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
    monkeypatch.setattr(
        measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
    )
    orig_fwd_observe = fwd_collection.TimeBudgetCollector._observe
    orig_perf = time.perf_counter_ns
    clock_offset = {"ns": 0}

    def shifted_clock() -> int:
        return orig_perf() + clock_offset["ns"]

    def fwd_observe_advance(
        self: fwd_collection.TimeBudgetCollector, stage: str, ordinal: int, counts: JsonObject
    ) -> JsonObject | None:
        res = orig_fwd_observe(self, stage, ordinal, counts)
        if stage == "score" and ordinal == 0 and res is not None:
            clock_offset["ns"] += 3_000_000_000
        return res

    monkeypatch.setattr(time, "perf_counter_ns", shifted_clock)
    monkeypatch.setattr(fwd_collection.TimeBudgetCollector, "_observe", fwd_observe_advance)
    # When: running the queued forward job through the real collector and replay verifier.
    with closing(FileStore(capped_fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(capped_fake.root, capped_fake.plan),
            expected_revision=0,
            client_request_id="fwd-wall-cap",
        )
        capped_result = run_queued_job(capped_fake.root, store)
    capped_bundle = (
        capped_fake.root
        / "build/benchmark"
        / str(require_array(capped_result["result_bundles"], "b")[0])
    )
    capped_raw = load_json(capped_bundle / "raw.json", "raw", canonical=True)
    capped_report = load_json(capped_bundle / "report.json", "report", canonical=True)
    capped_profile = load_json(capped_bundle / "profile.json", "profile", canonical=True)
    verify_time_budget_metadata(capped_bundle, capped_raw, capped_profile)
    # Then: partial intervals are kept, replay verifies wall time, and retry stays blocked.
    capped_meta = require_object(capped_raw["forward_session"], "forward_session")
    assert capped_meta["limit_reason"] == POINT_WALL_TIME_LIMIT_REASON
    assert capped_meta["outcome"] == "scored_outside_plan_limits"
    mixed_fwd = copy.deepcopy(capped_report)
    mixed_fwd["reason"] = f"fitness_cpu_busy_exceeded; {capped_report['reason']}"
    assert classify_retry_trigger(mixed_fwd, error_code=MACHINE_BUSY) is None
