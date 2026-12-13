"""Closed-schema report derivation tests for ordinary_train_session_completed_work_v1."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine.steady_step_memory import (
    EXTERNAL_MEMORY_ORIGIN,
    STEADY_MAIN_SCOPE,
)
from kamerton_benchmark.measurement.measurement_report import measurement_campaign
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.publication.wall_observation import (
    SESSION_BASIS,
    SESSION_LOAD_BASIS,
    SESSION_PREPARATION_BASIS,
    observe_wall,
)
from kamerton_benchmark.repeatability.assessment import apply_report_repeatability
from kamerton_benchmark.results.report import IDENTITY_FIELDS
from kamerton_benchmark.train_session.parameters import (
    TRAIN_SESSION_BASIS,
    TRAIN_SESSION_POLICY,
    TrainTimeBudget,
)
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainSessionPlan,
    TrainStage,
    assess_train_repeatability,
    check_finish_growth,
)
from kamerton_benchmark.train_session.report import derive_train_session_report
from kamerton_benchmark.train_session.session import (
    TrainSessionOutcome,
    derive_train_session_record,
)
from ordinary_session_test_support import SOURCE_BINDING

from train_session.test_train_session_policy import valid_train_parameters

_ROOT = Path(__file__).resolve().parents[4]
_SHA = "a" * 64
_REPORT_SCHEMA = "kamerton.benchmark-measurement-report/v1"
_START_COUNT = 3
_INTERVALS_PER_START = 3
_SLOW_COMPLETED_STARTS = 2


def _synthetic_empty_and_memory() -> tuple[JsonObject, JsonObject]:
    empty_ack: JsonObject = {
        "schema": "kamerton.benchmark-worker-response/v1",
        "kind": "session_ack",
        "acknowledgement": {"kind": "empty", "sequence": 1, "session_id": "0" * 32},
        "duration_ns": 1000,
        "wall_observation": observe_wall(100, 1100, SESSION_BASIS),
        "session_binding": {"session_id": "0" * 32, "initial_request_sha256": _SHA},
        "stderr": {"path": "session-stderr.bin", "byte_count": 0, "sha256": _SHA},
        "completed_total_work": 0,
        "utilization": None,
        "descendant_cleanup_status": None,
    }
    ext_mem: JsonObject = {
        "measurement_origin": EXTERNAL_MEMORY_ORIGIN,
        "figures_summed": False,
        "main_memory": {
            "status": "observed",
            "value_bytes": 65536,
            "per_session_bytes": [65536],
            "clear_refs_reset_applied": True,
            "sample_count": 1,
            "attempt_count": 1,
            "failure_count": 0,
            "scope": STEADY_MAIN_SCOPE,
            "reason": None,
        },
        "gpu_memory": None,
    }
    return empty_ack, ext_mem


def _synthetic_record(stage: TrainStage, duration_ns: int, work: int) -> JsonObject:
    budget = TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=2))
    plan = TrainSessionPlan(
        stage,
        budget,
        1 if stage == "score" else None,
        6 if stage == "score" else None,
        work if stage != "calibration" else None,
        measured_intervals=_INTERVALS_PER_START if stage == "score" else 1,
    )
    history = (
        [
            *[TrainExchange("warm", 1, 500_000_000) for _ in range(6)],
            *[TrainExchange("measured", work, duration_ns) for _ in range(_INTERVALS_PER_START)],
        ]
        if stage == "score"
        else [
            TrainExchange("ramp", 1, 500_000_000),
            *[TrainExchange("warm", 1, 500_000_000) for _ in range(5)],
            TrainExchange("calibration", 1, 10_000_000_000),
        ]
    )
    return derive_train_session_record(
        plan,
        history,
        TrainSessionOutcome("policy_complete", None, 16, 50_000_000, 10_000_000, _SHA),
    )


def _synthetic_interval(stage: TrainStage, ordinal: int, duration_ns: int, work: int) -> JsonObject:
    counts: JsonObject = {
        "session_work_limit": 16,
        "warm_round_work_count": 1 if stage == "score" else None,
        "warm_round_count": 6 if stage == "score" else None,
        "measured_work_count": work if stage != "calibration" else None,
        **({"measured_interval_count": _INTERVALS_PER_START} if stage == "score" else {}),
    }
    record = _synthetic_record(stage, duration_ns, work)
    empty_ack, ext_mem = _synthetic_empty_and_memory()
    sample: JsonObject = {
        "ordinal": ordinal,
        "sample_id": f"{stage}-{ordinal}",
        "request_id": f"req-{stage}-{ordinal}",
        "step_count": int(str(record["completed_total_work"])),
        "duration_ns": duration_ns if stage == "score" else None,
        "timing_scope": SESSION_TIMING_SCOPE,
        "artifact_files": [],
        "utilization": {
            "path": f"samples/{stage}-{ordinal}/util.json",
            "byte_count": 16,
            "sha256": _SHA,
        },
        "environment_diagnostics": {
            "poll_count": 1,
            "mains_online_throughout": True,
            "profile_values": ["performance"],
            "profile_assessable": True,
            "sensors": [],
            "sensor_inventory_complete": True,
            "interpretation": "interval_diagnostics_not_temperature_or_clock_gates",
        },
        "stage": stage,
        "session_context": {
            "kind": TRAIN_SESSION_BASIS,
            "policy": TRAIN_SESSION_POLICY,
            "stage": stage,
            "ordinal": ordinal,
            "source": SOURCE_BINDING,
            **counts,
            "point_started_ns": 1000,
            "prior_scored_run_ns": 0,
            "evidence_reserve": {"file_count": 10, "byte_count": 1024},
        },
        "session_time_budget": record,
        "session_empty": empty_ack,
        "preparation_to_ready": observe_wall(10, 50_000_010, SESSION_PREPARATION_BASIS),
        "load_to_ready": observe_wall(20, 50_000_020, SESSION_LOAD_BASIS),
        "finish_duration_ns": 10_000_000,
        "external_memory": ext_mem,
    }
    return {
        "position": {"stage": stage, "ordinal": ordinal},
        "counts": counts,
        "sample": sample,
        "before": healthy_boundary(),
        "after": healthy_boundary(),
    }


def _synthetic_session_start() -> JsonObject:
    return {
        **healthy_boundary(),
        "machine": {
            "schema": "kamerton.machine-identity/v1",
            "cpu_model_names": ["test-cpu"],
            "logical_cpu_count": 16,
            "physical_core_count": 8,
            "thread_siblings": ["0,1"],
            "gpu": None,
        },
        "source_checkout": {
            "schema": "kamerton.source-checkout/v1",
            "status": "observed",
            "commit": "17" * 20,
            "consumed_tree": "17" * 20,
            "reason": None,
        },
    }


_SYNTHETIC_EXECUTION: JsonObject = {
    "engine_id": "dotnet_educational",
    "backend_id": "cpu_scalar",
    "provider_id": "project_owned_scalar",
    "target_id": "cpu",
    "device_id": "host_cpu",
    "configuration_id": "dotnet_educational_cpu_scalar_fp32",
    "compute_dtype": "fp32",
    "storage_dtype": "fp32",
    "master_dtype": "fp32",
    "accumulation_dtype": "fp32",
    "materialization_permission": "forbid",
}

_SYNTHETIC_BINDING: JsonObject = {
    **SOURCE_BINDING,
    "engine_id": "dotnet_educational",
    "backend_id": "cpu_scalar",
    "route_id": "dotnet-educational-cpu",
    "qualification": None,
    "executable_sha256": _SHA,
    "executable_byte_count": 1024,
    "producer_identity_sha256": _SHA,
    "build_configuration": {
        "optimized": True,
        "instrumented_or_debug": False,
        "basis": "retained_actual_registry_build_argv",
        "commands": [["dotnet", "build"]],
        **SOURCE_BINDING,
    },
    "build_outputs": [],
    "environment": {},
    "gpu_device_path": None,
    "runtime_inputs": [],
    "prior_accepted_route_evidence_bound": False,
}


def _synthetic_raw_point(
    calibration: JsonObject, intervals: list[JsonValue], frozen: JsonObject
) -> JsonObject:
    scored_recs = [
        require_object(
            require_object(require_object(item, "i")["sample"], "s")["session_time_budget"], "r"
        )
        for item in intervals
    ]
    return {
        "campaign_id": f"campaign-{_SHA}",
        "cell_id": "train-cell-1",
        "decision_digests": {"MEAS-001": _SHA, "SCEN-001": _SHA},
        "declared_cell_ids": ["train-cell-1"],
        "job_id": "job-1",
        "plan_id": "plan-1",
        "plan_sha256": _SHA,
        "result_identity": _SHA,
        "state_directory_id": f"state-{_SHA}",
        "report_kind": "benchmark",
        "requested_execution": dict(_SYNTHETIC_EXECUTION),
        "measurement_parameters": valid_train_parameters(cycle_length=2),
        "timing_scope": SESSION_TIMING_SCOPE,
        "binding": dict(_SYNTHETIC_BINDING),
        "session_start": _synthetic_session_start(),
        "ipc_diagnostics": [],
        "warmup": [],
        "pairs": [],
        "correctness_samples": [],
        "train_session": {
            "policy": TRAIN_SESSION_POLICY,
            "outcome": "scored",
            "limit_reason": None,
            "training_inputs": {
                "distinct_example_count": 2,
                "batch_count": 2,
                "input_byte_count": 776,
            },
            "calibration": calibration,
            "finish_reference": None,
            "frozen": frozen,
            "intervals": intervals,
            "finish_growth_check": check_finish_growth(frozen, None, scored_recs),
            "repeatability_observation": assess_train_repeatability(
                scored_recs, declared_repeatable=False
            ),
            "scored_set_started": True,
            "scope_sha256": _SHA,
            "started_ns": 1000,
            "completed_ns": 90_000_000_000,
        },
    }


def _wrap_envelope(report: JsonObject) -> JsonObject:
    return {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": "report",
        "status": "success",
        "errors": [],
        "data": measurement_campaign([report]),
    }


def test_should_derive_schema_valid_train_session_reports_when_outcomes_vary() -> None:
    # Given: a complete 3-start x 3-interval raw train_session observation document
    calibration = _synthetic_interval("calibration", 0, 10_000_000_000, 1)
    intervals: list[JsonValue] = [
        _synthetic_interval("score", idx, 10_000_000_000 + idx * 1_000_000, 1)
        for idx in range(_START_COUNT)
    ]
    raw = _synthetic_raw_point(calibration, intervals, {"W": 1, "R_warm": 6, "N": 1, "L": 9})
    slow_raw = deepcopy(raw)
    slow_meta = require_object(slow_raw["train_session"], "ts")
    slow_meta["outcome"] = "scored_outside_plan_limits"
    slow_meta["limit_reason"] = "scored_run_budget_seconds"
    slow_meta["intervals"] = intervals[:_SLOW_COMPLETED_STARTS]
    build_raw = deepcopy(raw)
    build_raw["report_kind"] = "build"

    # When: deriving standard, slow outside-limits, and build-only reports
    report = apply_report_repeatability(
        derive_train_session_report(raw, _REPORT_SCHEMA, IDENTITY_FIELDS), raw
    )
    slow_report = apply_report_repeatability(
        derive_train_session_report(slow_raw, _REPORT_SCHEMA, IDENTITY_FIELDS), slow_raw
    )
    build_report = apply_report_repeatability(
        derive_train_session_report(build_raw, _REPORT_SCHEMA, IDENTITY_FIELDS), build_raw
    )

    # Then: every derived report satisfies command-envelope.schema.json and qualification rules
    assert report["measurement_basis"] == "ordinary_train_session_completed_work_v1"
    assert report["qualification"] == "unqualified"
    assert "training_numerics_not_verified" in str(report["reason"])
    assert report["measurement_claim"] == "none"
    assert report["permanent_engine_property"] is False
    assert report["publication_eligible"] is False
    assert report["ipc_subtracted"] is False
    assert report["estimator"] == "external_elapsed_ns_divided_by_acknowledged_completed_steps"
    assert report["training_speed_scope"] == "warmed_ordinary_session_completed_work_diagnostic"
    assert require_object(report["precision"], "precision")["confidence_interval_claim"] == "none"
    speed = require_object(report["training_speed"], "speed")
    assert speed["status"] == "observed"
    assert speed["median_ns"] == "10001000000"
    assert speed["minimum_ns"] == "10000000000"
    assert speed["maximum_ns"] == "10002000000"
    assert require_array(report["interval_estimates_ns_per_step"], "estimates")[0] == "10000000000"
    validate_public_document(_ROOT, "command-envelope.schema.json", _wrap_envelope(report))
    assert slow_report["qualification"] == "unqualified"
    assert require_object(slow_report["training_speed"], "speed")["status"] == "observed"
    validate_public_document(_ROOT, "command-envelope.schema.json", _wrap_envelope(slow_report))
    validate_public_document(_ROOT, "command-envelope.schema.json", _wrap_envelope(build_report))


def test_should_apply_repeatability_and_memory_guards_when_deriving_train_reports() -> None:
    # Given: a complete 3-start x 3-interval train_session raw point with bound correctness records
    calibration = _synthetic_interval("calibration", 0, 10_000_000_000, 1)
    intervals: list[JsonValue] = [
        _synthetic_interval("score", idx, 10_000_000_000 + idx * 1_000_000, 1)
        for idx in range(_START_COUNT)
    ]
    for idx, item in enumerate(intervals):
        sample = require_object(require_object(item, "iv")["sample"], "sample")
        out_sha = _SHA if idx < _START_COUNT - 1 else "b" * 64
        sample["repeatability_fingerprint"] = {
            "execution_id": f"exec-{idx}",
            "request_sha256": _SHA,
            "cohort_sha256": _SHA,
            "outputs": [
                {
                    "name": "next_parameters",
                    "contract_id": "kamerton:tensorpack:1.0",
                    "media_type": "application/vnd.kamerton.tensorpack.v1",
                    "byte_count": "16",
                    "sha256": out_sha,
                }
            ],
            "invocation": {
                "basis": "observed_worker_exchange_not_process_identity",
                "started_monotonic_ns": 1_000 + idx * 100,
                "completed_monotonic_ns": 1_050 + idx * 100,
                "worker_response_sha256": _SHA,
                "session_id": f"{idx:032x}",
            },
        }
        require_object(sample["session_time_budget"], "rec")["final_state_digest"] = out_sha
    nonrep_raw = _synthetic_raw_point(calibration, intervals, {"W": 1, "R_warm": 3, "N": 1, "L": 4})
    require_object(nonrep_raw["binding"], "b").update(
        prior_accepted_route_evidence_bound=True, measured_workload_evidence_bound=True
    )
    rep_raw = deepcopy(nonrep_raw)
    rep_meta = require_object(rep_raw["train_session"], "ts")
    rep_meta["outcome"] = "scored_unqualified"
    require_object(rep_meta["repeatability_observation"], "ro")["declared_repeatable"] = True

    # When: deriving reports for non-repeatable and declared-repeatable mismatched runs
    nonrep_report = apply_report_repeatability(
        derive_train_session_report(nonrep_raw, _REPORT_SCHEMA, IDENTITY_FIELDS), nonrep_raw
    )
    rep_report = apply_report_repeatability(
        derive_train_session_report(rep_raw, _REPORT_SCHEMA, IDENTITY_FIELDS), rep_raw
    )

    # Then: only declared-repeatable mismatches disqualify, and missing external_memory refuses
    assert nonrep_report["qualification"] == "qualified"
    assert require_object(nonrep_report["training_speed"], "speed")["status"] == "observed"
    assert require_object(nonrep_report["repeatability"], "rep")["status"] == "mismatched"
    assert rep_report["qualification"] == "unqualified"
    assert "declared_repeatability_mismatch" in str(rep_report["reason"])
    assert require_object(rep_report["training_speed"], "speed")["status"] == "observed"

    # And: dropping external_memory or intervals refuses fail-closed
    missing_mem_raw = deepcopy(nonrep_raw)
    first_iv = require_object(
        require_array(require_object(missing_mem_raw["train_session"], "ts")["intervals"], "iv")[0],
        "iv0",
    )
    require_object(first_iv["sample"], "s").pop("external_memory")
    with pytest.raises(BenchmarkError) as caught:
        derive_train_session_report(missing_mem_raw, _REPORT_SCHEMA, IDENTITY_FIELDS)
    assert caught.value.code == "BENCH_MEMORY_RECORD"
    assert "missing external_memory" in str(caught.value)

    missing_iv_raw = deepcopy(nonrep_raw)
    require_object(missing_iv_raw["train_session"], "ts").pop("intervals")
    with pytest.raises(BenchmarkError) as err_iv:
        derive_train_session_report(missing_iv_raw, _REPORT_SCHEMA, IDENTITY_FIELDS)
    assert err_iv.value.code == "BENCH_SESSION_REPLAY"
