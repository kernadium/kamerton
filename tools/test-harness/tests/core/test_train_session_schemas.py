"""Schema contract tests for ordinary_train_session_completed_work_v1 public documents."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    validate_public_document,
)

_ROOT = Path(__file__).resolve().parents[4]
_TRAIN_LABEL = "ordinary train session completed work, development diagnostic, not for publication"
_TRAIN_BASIS = "ordinary_train_session_completed_work_v1"
_TRAIN_TIMING_SCOPE = "ordinary_session_completed_work_batch_external_ack"
_TRAIN_SPEED_SCOPE = "warmed_ordinary_session_completed_work_diagnostic"
_SHA = "a" * 64


def _valid_step_times() -> JsonObject:
    return {
        "label": _TRAIN_LABEL,
        "compile_and_warmup_separated": True,
        "step_estimate_basis": _TRAIN_BASIS,
        "median_step_ns": "1250000",
        "spread": {
            "minimum_ns": "1240000",
            "maximum_ns": "1260000",
            "range_over_median": "0.016",
            "within_precision_rule": True,
        },
        "step_estimates_ns": ["1250000"] * 9,
        "warmup": {
            "round_work_count": 16,
            "round_count": 5,
            "stable": True,
            "stable_sessions": 8,
            "total_sessions": 8,
            "slowdown_flagged": False,
        },
        "step_counts": {"W": 16, "R_warm": 5, "N": 256, "L": 336},
        "training_inputs": {
            "distinct_example_count": 245760,
            "batch_count": 15,
            "input_byte_count": 32444160,
        },
        "load_to_ready_ns": {
            "median_ns": "420000000",
            "minimum_ns": 410000000,
            "maximum_ns": 430000000,
            "session_count": 8,
        },
        "finish_duration_ns": {
            "median_ns": "15000000",
            "minimum_ns": 14000000,
            "maximum_ns": 16000000,
            "session_count": 8,
            "reference_duration_ns": 14500000,
            "finish_growth_ratio": "-0.0005",
        },
        "outcome": "scored",
        "qualification": "unqualified",
        "qualification_reason": "training_numerics_not_verified",
        "timing_scope": _TRAIN_TIMING_SCOPE,
        "training_speed_scope": _TRAIN_SPEED_SCOPE,
    }


def _valid_external_memory() -> JsonObject:
    return {
        "source": "external_memory",
        "measurement_origin": "external_harness_os_and_driver",
        "figures_summed": False,
        "main_memory": {
            "status": "observed",
            "process_high_water": {
                "status": "observed",
                "value_bytes": 536870912,
                "per_session_bytes": [536870912] * 8,
                "clear_refs_reset_applied": True,
                "sample_count": 8,
                "attempt_count": 8,
                "failure_count": 0,
                "scope": "steady_step_post_warmup_vmhwm_after_clear_refs_reset",
                "reason": None,
            },
            "reason": None,
        },
        "gpu_memory": {
            "status": "observed",
            "graphics_memory": {
                "status": "observed",
                "value_bytes": 2147483648,
                "vram_bytes": 2147483648,
                "gtt_bytes": 0,
                "per_session_bytes": [2147483648] * 8,
                "polling_interval_ns": 100000000,
                "final_poll_attempted": True,
                "client_ids_deduplicated": True,
                "sample_count": 80,
                "attempt_count": 80,
                "failure_count": 0,
                "scope": ("per_process_drm_fdinfo_sampled_held_memory_including_runtime_pool"),
                "reason": None,
            },
            "reason": None,
        },
    }


def _valid_fair_comparison() -> JsonObject:
    return {
        "framework_versions": {
            "status": "not_recorded",
            "source": None,
            "runtime": None,
            "runtime_version": None,
            "components": [],
            "reason": "no_recorded_runtime",
        },
        "compute_threads": {
            "status": "not_recorded",
            "machine_physical_core_count": None,
            "machine_logical_cpu_count": None,
            "allocated_cpu_set": None,
            "allocated_cpu_count": None,
            "allocated_physical_core_count": None,
            "all_physical_cores_allocated": None,
            "configured_thread_controls": None,
            "observed_engine_thread_use": None,
            "reason": "no_recorded_threads",
        },
        "external_memory": _valid_external_memory(),
        "design_reasons": {
            "engine_id": "cpp_hip",
            "backward_mode": "handwritten_backward",
            "backward_reason": "explicit HIP kernel backward path",
            "source_files": ["src/cpp/engines/hip/source/engine.cpp"],
            "unused_framework_features": [],
        },
    }


def _valid_training_report() -> JsonObject:
    return {
        "schema": "kamerton.training-report/v1",
        "label": _TRAIN_LABEL,
        "measurement_basis": _TRAIN_BASIS,
        "training_plans": {
            "path": "training-plans.json",
            "byte_count": 128,
            "sha256": _SHA,
        },
        "rows": [
            {
                "route_id": "cpp-hip-rocm",
                "name": "C++ HIP",
                "device": "GPU",
                "network": "Network 1",
                "batch_size": 128,
                "optimizer": "adamw32",
                "point_id": "net1-b128-adamw32",
                "plan_id": "cpp-hip-rocm-training-net1-b128-adamw32",
                "status": "measured",
                "reason": None,
                "label": _TRAIN_LABEL,
                "step_times": _valid_step_times(),
                "fair_comparison": _valid_fair_comparison(),
                "phase_times": {
                    "status": "not_reported",
                    "reason": "no engine phase clocks",
                },
            }
        ],
    }


def _valid_plan_envelope() -> JsonObject:
    return {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": "plan",
        "status": "success",
        "errors": [],
        "data": {
            "kind": "plan",
            "plan_id": "train-session-plan",
            "plan_sha256": _SHA,
            "run_mode": "development",
            "publication_eligible": False,
            "cells": [
                {
                    "backend_id": "rocm",
                    "cell_id": "train-cell-1",
                    "engine_id": "cpp_hip",
                    "estimated_memory_bytes": 1024,
                    "operation": "train",
                    "phase_id": _TRAIN_BASIS,
                    "profile_id": "net1-b128-adamw32",
                    "resource_expectation_status": (
                        "not_authenticated_development_plan_hint_diagnostic_only"
                    ),
                }
            ],
        },
    }


def test_should_accept_train_session_report_when_contract_fields_match() -> None:
    # Given: a complete training report using ordinary_train_session_completed_work_v1
    valid = _valid_training_report()
    # When: validated against training-report.schema.json
    # Then: the completed-work training report passes, including when finish growth is flagged
    validate_public_document(_ROOT, "training-report.schema.json", valid)

    flagged = deepcopy(valid)
    _f_row, f_times, _f_mem = _row_parts(flagged)
    f_finish = require_object(f_times["finish_duration_ns"], "finish_duration_ns")
    f_finish["finish_growth_ratio"] = "0.05"
    f_times["outcome"] = "scored"
    f_times["qualification"] = "qualified"
    f_times["qualification_reason"] = "verified_train_session"
    validate_public_document(_ROOT, "training-report.schema.json", flagged)

    # And: invalid step_counts, wrong basis, and summed memory all refuse
    row = deepcopy(valid)
    row_obj = require_object(require_array(row["rows"], "rows")[0], "row")
    step_times = require_object(row_obj["step_times"], "step_times")
    step_times["step_counts"] = {"unknown_a": 1, "unknown_b": 2}
    with pytest.raises(BenchmarkError) as err_mn:
        validate_public_document(_ROOT, "training-report.schema.json", row)
    assert err_mn.value.code == "BENCH_PUBLIC_SCHEMA"

    wrong_basis = deepcopy(valid)
    wrong_basis["measurement_basis"] = "unknown_train_basis_a"
    with pytest.raises(BenchmarkError) as err_basis:
        validate_public_document(_ROOT, "training-report.schema.json", wrong_basis)
    assert err_basis.value.code == "BENCH_PUBLIC_SCHEMA"

    summed = deepcopy(valid)
    summed_row = require_object(require_array(summed["rows"], "rows")[0], "row")
    fair = require_object(summed_row["fair_comparison"], "fair_comparison")
    require_object(fair["external_memory"], "external_memory")["figures_summed"] = True
    with pytest.raises(BenchmarkError) as err_sum:
        validate_public_document(_ROOT, "training-report.schema.json", summed)
    assert err_sum.value.code == "BENCH_PUBLIC_SCHEMA"

    too_many = deepcopy(valid)
    too_many_row = require_object(require_array(too_many["rows"], "rows")[0], "row")
    require_object(too_many_row["step_times"], "step_times")["step_estimates_ns"] = ["1250000"] * 10
    with pytest.raises(BenchmarkError) as err_ten:
        validate_public_document(_ROOT, "training-report.schema.json", too_many)
    assert err_ten.value.code == "BENCH_PUBLIC_SCHEMA"


def test_should_allow_null_spread_only_when_training_estimate_is_partial() -> None:
    # Given: a partial training report stopped by scored_run_budget_seconds (spread is None)
    partial = _valid_training_report()
    _row, partial_times, _memory = _row_parts(partial)
    partial_times["outcome"] = "scored_outside_plan_limits"
    partial_times["qualification"] = "unqualified"
    partial_times["spread"] = None
    partial_times["step_estimates_ns"] = ["1250000"] * 3

    # When: validated against training-report.schema.json
    # Then: partial scored_outside_plan_limits passes with null spread
    validate_public_document(_ROOT, "training-report.schema.json", partial)

    # And: partial scored_outside_plan_limits with a non-null spread refuses fail-closed
    partial_with_spread = deepcopy(partial)
    _p_row, p_times, _p_mem = _row_parts(partial_with_spread)
    p_times["spread"] = _valid_step_times()["spread"]
    with pytest.raises(BenchmarkError) as err_partial_spread:
        validate_public_document(_ROOT, "training-report.schema.json", partial_with_spread)
    assert err_partial_spread.value.code == "BENCH_PUBLIC_SCHEMA"

    # And: unmeasurable_within_plan_limits with a non-null median refuses fail-closed
    unmeasurable_with_median = deepcopy(partial)
    _u_row, u_times, _u_mem = _row_parts(unmeasurable_with_median)
    u_times["outcome"] = "unmeasurable_within_plan_limits"
    with pytest.raises(BenchmarkError) as err_unmeasurable:
        validate_public_document(_ROOT, "training-report.schema.json", unmeasurable_with_median)
    assert err_unmeasurable.value.code == "BENCH_PUBLIC_SCHEMA"

    # And: complete scored / scored_unqualified rows with median_step_ns still refuse null spread
    for complete_outcome in ("scored", "scored_unqualified"):
        missing_spread = _valid_training_report()
        _c_row, c_times, _c_mem = _row_parts(missing_spread)
        c_times["outcome"] = complete_outcome
        c_times["spread"] = None
        with pytest.raises(BenchmarkError) as err_complete:
            validate_public_document(_ROOT, "training-report.schema.json", missing_spread)
        assert err_complete.value.code == "BENCH_PUBLIC_SCHEMA"


def test_should_accept_train_session_plan_envelope_when_train_phase_matches_contract() -> None:
    # Given: a command envelope plan projection for ordinary_train_session_completed_work_v1
    valid = _valid_plan_envelope()
    validate_public_document(_ROOT, "command-envelope.schema.json", valid)

    # When: phase_id uses an unknown train phase
    # Then: the closed command-envelope schema refuses it
    rejected = deepcopy(valid)
    data = require_object(rejected["data"], "data")
    cell = require_object(require_array(data["cells"], "cells")[0], "cell")
    cell["phase_id"] = "unknown_train_phase_a"
    with pytest.raises(BenchmarkError) as caught:
        validate_public_document(_ROOT, "command-envelope.schema.json", rejected)
    assert caught.value.code == "BENCH_PUBLIC_SCHEMA"


def _row_parts(document: JsonObject) -> tuple[JsonObject, JsonObject, JsonObject]:
    row = require_object(require_array(document["rows"], "rows")[0], "row")
    step_times = require_object(row["step_times"], "step_times")
    memory = require_object(
        require_object(row["fair_comparison"], "fair_comparison")["external_memory"],
        "external_memory",
    )
    return row, step_times, memory


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("device-wide-gpu-as-observed", id="device-wide-gpu-as-observed"),
        pytest.param("steady-main-no-clear-refs", id="steady-main-no-clear-refs"),
        pytest.param("steady-main-observed-with-reason", id="steady-main-observed-with-reason"),
        pytest.param("process-gpu-no-final-poll", id="process-gpu-no-final-poll"),
        pytest.param("process-gpu-null-vram", id="process-gpu-null-vram"),
        pytest.param("process-gpu-observed-with-reason", id="process-gpu-observed-with-reason"),
        pytest.param("outside-plan-limits-marked-qualified", id="outside-plan-limits-qualified"),
    ),
)
def test_should_refuse_fail_open_defects_when_memory_or_qualification_violates_schema(
    defect: str,
) -> None:
    # Given: a valid training report mutated with a single fail-open memory or qualification defect
    document = _valid_training_report()
    _row, step_times, memory = _row_parts(document)
    _apply_fail_open_defect(step_times, memory, defect)

    # When: validated against training-report.schema.json
    # Then: the closed schema refuses the defective payload
    with pytest.raises(BenchmarkError) as caught:
        validate_public_document(_ROOT, "training-report.schema.json", document)
    assert caught.value.code == "BENCH_PUBLIC_SCHEMA"


def _apply_fail_open_defect(step_times: JsonObject, memory: JsonObject, defect: str) -> None:
    main_hwm = require_object(
        require_object(memory["main_memory"], "main_memory")["process_high_water"],
        "process_high_water",
    )
    gpu_block = require_object(memory["gpu_memory"], "gpu_memory")
    gpu_mem = require_object(gpu_block["graphics_memory"], "graphics_memory")
    if defect == "device-wide-gpu-as-observed":
        gpu_block["graphics_memory"] = {
            "status": "observed",
            "scope": "device_wide_vram_and_gtt_including_all_clients_not_process_attributed",
            "attempt_count": 1,
            "failure_count": 0,
            "reason": None,
            "devices": [],
        }
    elif defect == "steady-main-no-clear-refs":
        main_hwm["clear_refs_reset_applied"] = False
    elif defect == "steady-main-observed-with-reason":
        main_hwm["reason"] = "clear_refs_failed"
    elif defect == "process-gpu-no-final-poll":
        gpu_mem["final_poll_attempted"] = False
    elif defect == "process-gpu-null-vram":
        gpu_mem["vram_bytes"] = None
    elif defect == "process-gpu-observed-with-reason":
        gpu_mem["reason"] = "poll_failed"
    elif defect == "outside-plan-limits-marked-qualified":
        step_times["outcome"] = "scored_outside_plan_limits"
        step_times["spread"] = None
        step_times["qualification"] = "qualified"
