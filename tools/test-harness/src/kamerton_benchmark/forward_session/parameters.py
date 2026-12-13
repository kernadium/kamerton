"""Explicit forward measurement identities and finite session declarations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..runtime.routes import admitted_julia_route
from ..time_budget.duration_schedule import session_interval_durations_ns

if TYPE_CHECKING:
    from ..models import BenchmarkCell

SESSION_BASIS = "ordinary_forward_session_completed_work_v1"
SESSION_TIMING_SCOPE = "ordinary_session_completed_work_batch_external_ack"
# The wired BF16 routes the session method admits, as (engine, configuration) pairs.
# The Rust optimized engine uses its portable runtime-dispatch CPU route, which selects
# the CPU instruction level and inline/owned-pool scheduling at runtime.
SESSION_ROUTES = frozenset(
    {
        ("cpp_hip", "cpp_hip_rocm_gfx1151_bf16"),
        ("cpp_kokkos", "cpp_kokkos_rocm_gfx1151_bf16"),
        ("dotnet_educational", "dotnet_educational_cpu_scalar_bf16"),
        ("dotnet_optimized", "dotnet_optimized_cpu_simd_bf16"),
        ("rust_educational", "rust_educational_cpu_scalar_bf16"),
        ("rust_cubecl", "rust_cubecl_cubecl_hip_bf16"),
        ("rust_burn", "rust_burn_flex_bf16"),
        ("rust_burn", "rust_burn_rocm_bf16"),
        ("mojo", "mojo_cpu_scalar_bf16"),
        ("mojo", "mojo_gpu_max_bf16"),
        ("julia", "case1a_bf16"),
        ("julia", "native_resident_phase"),
        ("python_jax", "jax_grad"),
        ("python_iree", "python_iree_test"),
        ("python_triton", "graph_forward_test"),
        ("rust_optimized", "rust_optimized_cpu_portable_bf16"),
    }
)


def session_route_matches(engine_id: str, execution: JsonObject) -> bool:
    if engine_id == "python_pytorch":
        target = execution.get("target_id")
        return target in ("cpu", "rocm") and execution == {
            "engine_id": engine_id,
            "backend_id": "pytorch",
            "provider_id": "torch",
            "configuration_id": f"pytorch_{target}_bf16",
            "target_id": target,
            "device_id": "cpu" if target == "cpu" else "gpu0",
            "master_dtype": "fp32",
            "accumulation_dtype": "fp32",
            "compute_dtype": "bf16",
            "storage_dtype": "bf16",
            "materialization_permission": "forbid",
        }
    route = (engine_id, require_string(execution.get("configuration_id"), "route"))
    if route not in SESSION_ROUTES:
        return False
    if engine_id == "julia":
        try:
            shipping = admitted_julia_route(engine_id, execution)
        except BenchmarkError:
            return False
        return route[1] == (
            "case1a_bf16" if shipping.backend_id == "cpu_blas" else "native_resident_phase"
        )
    if route != ("mojo", "mojo_cpu_scalar_bf16"):
        return True
    # A diagnostic name for the existing ordinary scalar owner, not a new
    # capability/qualification claim or permission to substitute another mode.
    return execution == {
        "engine_id": "mojo",
        "configuration_id": "mojo_cpu_scalar_bf16",
        "backend_id": "cpu_scalar",
        "provider_id": "project_owned_scalar",
        "target_id": "cpu",
        "device_id": "host_cpu",
        "storage_dtype": "bf16",
        "compute_dtype": "bf16",
        "master_dtype": "fp32",
        "accumulation_dtype": "fp32",
        "materialization_permission": "forbid",
    }


def is_session(parameters: JsonObject) -> bool:
    return parameters.get("measurement_basis") == SESSION_BASIS


def session_settings(parameters: JsonObject) -> JsonObject:
    """Return the validated time-budget settings for a forward session plan."""
    return require_object(parameters["session_time_budget"], "forward session time budget")


def supplemental_work(parameters: JsonObject, observations: JsonObject) -> int:
    metadata = require_object(observations["forward_session"], "forward session")
    # One ordinary single request observes memory after timing. Forward memory does not grow
    # with the count, and single requests keep their 4096-forward limit (contract).
    frozen = metadata["frozen"]
    measured = (
        require_object(require_object(frozen, "frozen")["counts"], "counts")["measured_work_count"]
        if frozen is not None
        else 1
    )
    cycle = require_integer(parameters["inference_cycle_length"], 1, 4096, "K")
    return max(cycle, min(require_integer(measured, 1, (1 << 31) - 1, "measured work"), 4096))


def session_observations(metadata: JsonObject) -> list[JsonValue]:
    """Every retained session of a point: calibration then scored intervals."""
    intervals = require_array(metadata["intervals"], "intervals")
    calibration = metadata["calibration"]
    return [*([] if calibration is None else [calibration]), *intervals]


def is_single_start_slow_calibration(calibration: JsonValue) -> bool:
    """True when the calibration start itself carried a single timed measured pass."""
    if not isinstance(calibration, dict):
        return False
    sample = calibration.get("sample")
    record = sample.get("session_time_budget") if isinstance(sample, dict) else None
    if not isinstance(record, dict):
        return False
    return record.get("stage") == "calibration" and bool(session_interval_durations_ns(record))


def timed_forward_observations(metadata: JsonObject) -> list[JsonValue]:
    """Retained forward sessions carrying timed intervals: scored starts or single-start slow."""
    intervals = require_array(metadata.get("intervals", []), "intervals")
    if intervals:
        return intervals
    calibration = metadata.get("calibration")
    if calibration is not None and is_single_start_slow_calibration(calibration):
        return [calibration]
    return []


def require_session_cells(parameters: JsonObject | None, cells: tuple[BenchmarkCell, ...]) -> None:
    if (
        parameters is not None
        and is_session(parameters)
        and any(
            not session_route_matches(cell.engine_id, cell.requested_execution)
            or cell.phase_id != SESSION_BASIS
            for cell in cells
        )
    ):
        raise BenchmarkError(
            "BENCH_SESSION_ROUTE",
            "forward sessions admit only the registered BF16 session routes",
        )
