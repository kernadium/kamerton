"""Authored finite interval declarations; no dataset, native engine or wall-time result."""

from pathlib import Path

from benchmark_measurement_support import healthy_boundary, measurement_parameters
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.scaling_check import scaling_check
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE


def session_start_with_identity() -> JsonObject:
    """A healthy session-start boundary carrying synthetic machine and checkout metadata."""
    boundary = healthy_boundary()
    boundary["machine"] = {
        "schema": "kamerton.machine-identity/v1",
        "cpu_model_names": ["Synthetic Test CPU"],
        "logical_cpu_count": 32,
        "physical_core_count": 16,
        "thread_siblings": [f"{core * 2}-{core * 2 + 1}" for core in range(16)],
        "gpu": None,
    }
    boundary["source_checkout"] = {
        "schema": "kamerton.source-checkout/v1",
        "status": "observed",
        "commit": "c0" * 20,
        "consumed_tree": "17" * 20,
        "reason": None,
    }
    return boundary


def time_budget_parameters() -> JsonObject:
    """Standalone forward session time-budget parameters for synthetic unit tests."""
    value = measurement_parameters(Path("/synthetic/shared.lock"))
    for key in ("train_cycle_length", "session_time_budget", "state_retention"):
        value.pop(key, None)
    value.update(
        measurement_basis=SESSION_BASIS,
        inference_cycle_length=1,
        sampling={
            "interval_count": 9,
            "starts_per_point": 3,
            "interval_schedule": [3, 3, 3],
            "stable_last": 3,
            "stable_ratio_max": "1.10",
        },
        session_time_budget={
            "warm_round_target_ns": 100_000_000,
            "warm_minimum_ns": 2_000_000_000,
            "warm_maximum_ns": 60_000_000_000,
            "min_warm_rounds": 6,
            "warm_time_cap_seconds": 600,
            "target_duration_ns": 1_000_000_000,
            "scored_run_budget_seconds": 600,
            "point_wall_time_limit_seconds": 5400,
            "load_compile_budget_seconds": 600,
            "slowdown_ratio_max": "1.10",
            "evidence_byte_limit": 128 << 20,
            "evidence_file_limit": 4096,
            "change": None,
        },
    )
    return value


def synthetic_forward_raw(
    metadata: JsonObject,
    parameters: JsonObject,
    source_binding: JsonObject,
) -> JsonObject:
    """Attach scaling_check and wrap synthetic forward_session metadata in a raw record."""
    metadata["scaling_check"] = scaling_check(metadata, parameters)
    return {
        "measurement_parameters": parameters,
        "forward_session": metadata,
        "report_kind": "benchmark",
        "requested_execution": {},
        "session_start": session_start_with_identity(),
        "timing_scope": SESSION_TIMING_SCOPE,
        "ipc_diagnostics": [],
        "binding": {
            **source_binding,
            "executable_sha256": "a" * 64,
            "engine_id": "TEST_ONLY_SYNTHETIC",
            "build_configuration": {},
            "qualification": None,
            "prior_accepted_route_evidence_bound": False,
        },
    }
