"""Current interval method refuses mixed counts and any relaxation of its finite bounds."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.forward_session.parameters import (
    SESSION_BASIS,
    require_session_cells,
)
from kamerton_benchmark.forward_session.plan_preparation import load_session_settings
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_object,
)
from kamerton_benchmark.measurement.measurement_parameters import validate_measurement_parameters
from kamerton_benchmark.models import BenchmarkCell
from meas_policy_test_support import load_synthetic_session_settings

from .support import time_budget_parameters

_ROOT = Path(__file__).resolve().parents[4]


def _mojo_cpu_execution() -> JsonObject:
    return {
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


@pytest.mark.parametrize(
    ("engine_id", "configuration_id"),
    [
        pytest.param("cpp_hip", "cpp_hip_rocm_gfx1151_bf16", id="cpp-hip-bf16"),
        pytest.param("cpp_kokkos", "cpp_kokkos_rocm_gfx1151_bf16", id="cpp-kokkos-bf16"),
        pytest.param(
            "dotnet_educational", "dotnet_educational_cpu_scalar_bf16", id="dotnet-educational-bf16"
        ),
        pytest.param(
            "dotnet_optimized", "dotnet_optimized_cpu_simd_bf16", id="dotnet-optimized-bf16"
        ),
        pytest.param(
            "rust_educational", "rust_educational_cpu_scalar_bf16", id="rust-educational-bf16"
        ),
        pytest.param("rust_cubecl", "rust_cubecl_cubecl_hip_bf16", id="rust-cubecl-bf16"),
        pytest.param("rust_burn", "rust_burn_flex_bf16", id="rust-burn-flex-bf16"),
        pytest.param("rust_burn", "rust_burn_rocm_bf16", id="rust-burn-rocm-bf16"),
        pytest.param("mojo", "mojo_cpu_scalar_bf16", id="mojo-cpu-scalar-bf16"),
        pytest.param("mojo", "mojo_gpu_max_bf16", id="mojo-gpu-max-bf16"),
        pytest.param("julia", "case1a_bf16", id="julia-openblas"),
        pytest.param("julia", "native_resident_phase", id="julia-reactant"),
        pytest.param("python_jax", "jax_grad", id="python-jax-grad"),
        pytest.param("python_iree", "python_iree_test", id="python-iree-test"),
        pytest.param("python_triton", "graph_forward_test", id="python-triton-graph-forward"),
        pytest.param(
            "rust_optimized", "rust_optimized_cpu_portable_bf16", id="rust-optimized-portable-bf16"
        ),
    ],
)
def test_should_admit_reviewed_route_when_session_route_is_selected(
    engine_id: str, configuration_id: str
) -> None:
    # Given: A wired BF16 route in the session phase.
    julia_plan = "julia-cpu" if configuration_id == "case1a_bf16" else "julia-gpu"
    cell = cast(
        BenchmarkCell,
        SimpleNamespace(
            engine_id=engine_id,
            requested_execution=(
                _mojo_cpu_execution()
                if (engine_id, configuration_id) == ("mojo", "mojo_cpu_scalar_bf16")
                else load_synthetic_session_settings(
                    Path(f"benchmarks/plans/{julia_plan}-forward-session.json")
                ).execution
                if engine_id == "julia"
                else {"configuration_id": configuration_id}
            ),
            phase_id=SESSION_BASIS,
        ),
    )
    # When: The session route guard evaluates the cell.
    require_session_cells(time_budget_parameters(), (cell,))
    # Then: The reviewed route is admitted without error.
    assert cell.phase_id == SESSION_BASIS


@pytest.mark.parametrize(
    ("engine_id", "configuration_id", "phase"),
    [
        pytest.param(
            "cpp_hip", "cpp_hip_unknown_configuration_a", SESSION_BASIS, id="cpp-hip-unknown-cfg"
        ),
        pytest.param(
            "cpp_kokkos", "cpp_kokkos_rocm_gfx1151_fp32", SESSION_BASIS, id="cpp-kokkos-fp32"
        ),
        pytest.param(
            "cpp_hip", "cpp_kokkos_rocm_gfx1151_bf16", SESSION_BASIS, id="cpp-hip-with-kokkos"
        ),
        pytest.param(
            "cpp_kokkos", "cpp_hip_rocm_gfx1151_bf16", SESSION_BASIS, id="cpp-kokkos-with-hip"
        ),
        pytest.param(
            "dotnet_educational",
            "dotnet_optimized_cpu_simd_bf16",
            SESSION_BASIS,
            id="dotnet-educational-with-optimized",
        ),
        pytest.param(
            "dotnet_optimized",
            "dotnet_educational_cpu_scalar_bf16",
            SESSION_BASIS,
            id="dotnet-optimized-with-educational",
        ),
        pytest.param(
            "dotnet_optimized",
            "dotnet_optimized_cpu_simd_fp32",
            SESSION_BASIS,
            id="dotnet-optimized-fp32",
        ),
        pytest.param(
            "python_jax",
            "dotnet_optimized_cpu_simd_bf16",
            SESSION_BASIS,
            id="python-jax-with-dotnet",
        ),
        pytest.param(
            "python_jax",
            "unsupported_route_id",
            SESSION_BASIS,
            id="unsupported-jax-configuration-id",
        ),
        pytest.param(
            "dotnet_optimized",
            "dotnet_optimized_cpu_simd_bf16",
            "ordinary_train_session_completed_work_v1",
            id="dotnet-optimized-in-train-phase",
        ),
        pytest.param(
            "rust_educational",
            "rust_educational_cpu_scalar_fp32",
            SESSION_BASIS,
            id="rust-educational-fp32",
        ),
        pytest.param(
            "rust_cubecl", "rust_cubecl_cubecl_hip_fp32", SESSION_BASIS, id="rust-cubecl-fp32"
        ),
        pytest.param("rust_burn", "rust_burn_flex_fp32", SESSION_BASIS, id="rust-burn-flex-fp32"),
        pytest.param(
            "rust_burn",
            "rust_cubecl_cubecl_hip_bf16",
            SESSION_BASIS,
            id="rust-burn-with-cubecl",
        ),
        pytest.param(
            "rust_cubecl", "rust_burn_rocm_bf16", SESSION_BASIS, id="rust-cubecl-with-burn"
        ),
        pytest.param(
            "rust_educational",
            "rust_optimized_cpu_portable_bf16",
            SESSION_BASIS,
            id="rust-educational-with-optimized-portable-bf16",
        ),
        pytest.param(
            "rust_optimized",
            "rust_educational_cpu_scalar_bf16",
            SESSION_BASIS,
            id="rust-optimized-with-educational",
        ),
        pytest.param(
            "mojo",
            "rust_optimized_cpu_portable_bf16",
            SESSION_BASIS,
            id="mojo-with-optimized-portable-bf16",
        ),
        pytest.param("mojo", "mojo_cpu_scalar_fp32", SESSION_BASIS, id="mojo-cpu-fp32"),
        pytest.param("mojo", "mojo_cpu_scalar_fp16", SESSION_BASIS, id="mojo-cpu-fp16"),
        pytest.param(
            "mojo",
            "mojo_cpu_scalar_bf16",
            "ordinary_train_session_completed_work_v1",
            id="mojo-cpu-train",
        ),
        pytest.param(
            "rust_optimized", "mojo_cpu_scalar_bf16", SESSION_BASIS, id="mojo-cpu-other-engine"
        ),
        pytest.param(
            "rust_optimized", "mojo_gpu_max_bf16", SESSION_BASIS, id="rust-optimized-with-mojo-gpu"
        ),
        pytest.param(
            "rust_optimized",
            "rust_optimized_unknown_route_fp32",
            SESSION_BASIS,
            id="rust-optimized-unknown-route-fp32",
        ),
        pytest.param(
            "rust_optimized",
            "rust_optimized_cpu_portable_fp32",
            SESSION_BASIS,
            id="rust-optimized-portable-fp32",
        ),
        pytest.param(
            "rust_optimized",
            "rust_optimized_unknown_route_bf16",
            SESSION_BASIS,
            id="rust-optimized-unknown-route-bf16",
        ),
        pytest.param(
            "rust_optimized",
            "dotnet_optimized_cpu_simd_bf16",
            SESSION_BASIS,
            id="rust-optimized-with-dotnet",
        ),
        pytest.param(
            "dotnet_optimized",
            "rust_optimized_cpu_portable_bf16",
            SESSION_BASIS,
            id="dotnet-optimized-with-optimized-portable-bf16",
        ),
        pytest.param(
            "rust_optimized",
            "rust_optimized_cpu_portable_bf16",
            "ordinary_train_session_completed_work_v1",
            id="optimized-portable-bf16-in-train-phase",
        ),
    ],
)
def test_should_refuse_unreviewed_pair_when_session_route_is_selected(
    engine_id: str, configuration_id: str, phase: str
) -> None:
    # Given: A route identity crossing engines, dtypes or phase boundaries.
    cell = cast(
        BenchmarkCell,
        SimpleNamespace(
            engine_id=engine_id,
            requested_execution=(
                _mojo_cpu_execution()
                if configuration_id == "mojo_cpu_scalar_bf16"
                else {"configuration_id": configuration_id}
            ),
            phase_id=phase,
        ),
    )
    # When: The actual route guard evaluates the unreviewed pair.
    with pytest.raises(BenchmarkError) as caught:
        require_session_cells(time_budget_parameters(), (cell,))
    # Then: The route guard refuses even though each name may exist separately.
    assert caught.value.code == "BENCH_SESSION_ROUTE"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("engine_id", "rust_educational", id="other-engine"),
        pytest.param("configuration_id", "mojo_cpu_scalar_fp32", id="other-configuration"),
        pytest.param("backend_id", "gpu_max", id="other-backend"),
        pytest.param("provider_id", "project_owned_max", id="other-provider"),
        pytest.param("target_id", "gpu", id="other-target"),
        pytest.param("device_id", "hip_gpu0", id="other-device"),
        pytest.param("storage_dtype", "fp32", id="other-storage"),
        pytest.param("compute_dtype", "fp16", id="other-compute"),
        pytest.param("master_dtype", "bf16", id="other-master"),
        pytest.param("accumulation_dtype", "bf16", id="other-accumulation"),
        pytest.param("materialization_permission", "allow", id="materialization"),
        pytest.param("unknown", "extra", id="unknown-field"),
    ],
)
def test_should_refuse_changed_cpu_tuple_when_session_or_settings_is_selected(
    tmp_path: Path, field: str, value: str
) -> None:
    # Given: the diagnostic CPU plan with exactly one route field changed.
    document = load_json(_ROOT / "benchmarks/plans/mojo-cpu-forward-session.json", "settings")
    execution = require_object(document["requested_execution"], "execution")
    execution[field] = value
    cell = cast(
        BenchmarkCell,
        SimpleNamespace(engine_id="mojo", requested_execution=execution, phase_id=SESSION_BASIS),
    )
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(document))
    # When: both settings preparation and the actual session route guard see that tuple.
    with pytest.raises(BenchmarkError) as route_failure:
        require_session_cells(time_budget_parameters(), (cell,))
    with pytest.raises(BenchmarkError) as settings_failure:
        load_session_settings(tmp_path, path)
    # Then: the diagnostic name cannot authorize a different mode or capability.
    assert route_failure.value.code == settings_failure.value.code == "BENCH_SESSION_ROUTE"


def test_should_keep_sampling_identical_when_mojo_cpu_diagnostic_settings_are_loaded() -> None:
    # Given: the committed CPU and MAX diagnostic plans, without runtime observations.
    cpu = load_synthetic_session_settings(Path("benchmarks/plans/mojo-cpu-forward-session.json"))
    gpu = load_synthetic_session_settings(Path("benchmarks/plans/mojo-max-forward-session.json"))
    # When: the descriptive change record is separated from the measurement parameters.
    cpu_parameters = copy.deepcopy(require_object(cpu.document["measurement_parameters"], "CPU"))
    gpu_parameters = copy.deepcopy(require_object(gpu.document["measurement_parameters"], "GPU"))
    require_object(cpu_parameters["session_time_budget"], "CPU sampling").pop("change")
    require_object(gpu_parameters["session_time_budget"], "GPU sampling").pop("change")
    # Then: only the existing CPU tuple is selected; no counts, thresholds or workload change.
    assert cpu.execution == _mojo_cpu_execution()
    assert cpu_parameters == gpu_parameters
    assert cpu.case == gpu.case
    assert cpu.document["cell"] == gpu.document["cell"]


def test_should_validate_time_budget_parameters_when_a_session_plan_is_parsed() -> None:
    # Given: The closed forward-session measurement parameters.
    declared = time_budget_parameters()
    # When: The parameters are validated.
    validated = validate_measurement_parameters(declared)
    # Then: Validation preserves the parameters cleanly.
    assert validated == declared


@pytest.mark.parametrize(
    ("group", "name", "value", "expected_code", "expected_message"),
    [
        pytest.param(
            "session_time_budget",
            "warm_round_target_ns",
            0,
            "BENCH_SCHEMA_TYPE",
            "warm round target must be an integer",
            id="warm-round-target-zero",
        ),
        pytest.param(
            "session_time_budget",
            "warm_minimum_ns",
            0,
            "BENCH_SCHEMA_TYPE",
            "warm minimum must be an integer",
            id="warm-minimum-zero",
        ),
        pytest.param(
            "session_time_budget",
            "warm_maximum_ns",
            1,
            "BENCH_SCHEMA_TYPE",
            "warm maximum must be an integer",
            id="warm-maximum-below-minimum",
        ),
        pytest.param(
            "session_time_budget",
            "target_duration_ns",
            0,
            "BENCH_SCHEMA_TYPE",
            "target duration must be an integer",
            id="target-duration-zero",
        ),
        pytest.param(
            "session_time_budget",
            "scored_run_budget_seconds",
            0,
            "BENCH_SCHEMA_TYPE",
            "scored run budget seconds must be an integer",
            id="scored-run-budget-zero",
        ),
        pytest.param(
            "session_time_budget",
            "scored_run_budget_seconds",
            3601,
            "BENCH_SCHEMA_TYPE",
            "scored run budget seconds must be an integer",
            id="scored-run-budget-exceeded",
        ),
        pytest.param(
            "session_time_budget",
            "load_compile_budget_seconds",
            0,
            "BENCH_SCHEMA_TYPE",
            "load compile budget seconds must be an integer",
            id="load-compile-budget-zero",
        ),
        pytest.param(
            "session_time_budget",
            "evidence_file_limit",
            4097,
            "BENCH_SCHEMA_TYPE",
            "evidence files must be an integer",
            id="evidence-files-exceeded",
        ),
        pytest.param(
            "session_time_budget",
            "evidence_byte_limit",
            (128 << 20) + 1,
            "BENCH_SCHEMA_TYPE",
            "evidence bytes must be an integer",
            id="evidence-bytes-exceeded",
        ),
        pytest.param(
            "sampling",
            "interval_count",
            7,
            "BENCH_SESSION_POLICY",
            "interval_schedule must sum to interval_count",
            id="interval-count-relaxed",
        ),
        pytest.param(
            "sampling",
            "stable_ratio_max",
            "1.11",
            "BENCH_SESSION_POLICY",
            "keeps 3 starts x 3 intervals",
            id="stable-ratio-relaxed",
        ),
        pytest.param(
            "precision",
            "maximum_ratio",
            "0.11",
            "BENCH_SESSION_PRECISION",
            "selected interval precision differs",
            id="precision-ratio-relaxed",
        ),
        pytest.param(
            "precision",
            "positive_estimates_required",
            1,
            "BENCH_SESSION_PRECISION",
            "selected interval precision differs",
            id="positive-estimates-relaxed",
        ),
    ],
)
def test_should_refuse_changed_bounds_when_interval_parameters_are_parsed(
    group: str,
    name: str,
    value: JsonValue,
    expected_code: str,
    expected_message: str,
) -> None:
    # Given: Forward-session parameters with one finite bound relaxed.
    declared = time_budget_parameters()
    require_object(declared[group], group)[name] = value
    # When: The measurement parameter validator checks the mutated document.
    with pytest.raises(BenchmarkError, match=expected_message) as caught:
        validate_measurement_parameters(declared)
    # Then: The relaxed bound is refused with its exact error code and reason.
    assert caught.value.code == expected_code


def test_should_refuse_unsupported_fields_when_session_method_is_selected() -> None:
    # Given: Forward-session parameters carrying an unsupported count field.
    declared = time_budget_parameters()
    declared["unknown_counts"] = {"count": 1}
    # When: The measurement parameter validator checks the document.
    with pytest.raises(BenchmarkError, match="unknown=\\['unknown_counts'\\]") as caught:
        validate_measurement_parameters(declared)
    # Then: Mixing unsupported fields into the session method is refused.
    assert caught.value.code == "BENCH_SCHEMA_FIELDS"
