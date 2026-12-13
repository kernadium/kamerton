"""Fair-comparison extractor tests for versions, threads, memory, and design reasons."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.fair_comparison.design_reasons import load_engine_design_reasons
from kamerton_benchmark.fair_comparison.extractors import (
    extract_compute_threads,
    extract_fair_comparison_context,
    extract_framework_versions,
)
from kamerton_benchmark.forward_session.thread_use import BASIS as THREAD_USE_BASIS
from kamerton_benchmark.forward_session.thread_use import SCOPE as THREAD_USE_SCOPE
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.machine.measurement_memory_observer import GPU_SCOPE
from kamerton_benchmark.publication.same_computation import same_computation

_ROOT = Path(__file__).resolve().parents[4]
_PHYSICAL_CORES = 16


def _valid_engine_thread_use() -> JsonObject:
    return {
        "status": "observed",
        "median_threads_used": "16.000",
        "interval_threads_used": ["16.000"],
        "intervals": [
            {
                "status": "observed",
                "elapsed_ns": 1_000_000_000,
                "source": "proc_pid_stat_utime_plus_stime_clock_ticks",
                "resolution_ns": 10_000_000,
                "engine_cpus": list(range(32)),
                "cpu_time_ns": 16_000_000_000,
                "process_count": 1,
                "threads_used": "16.000",
            }
        ],
        "basis": THREAD_USE_BASIS,
        "scope": THREAD_USE_SCOPE,
        "source": "proc_pid_stat_utime_plus_stime_clock_ticks",
        "resolution_ns": 10_000_000,
        "cpu_set": {"cpus": "0-31", "cpu_count": 32},
    }


def _runtime_identity_report(identity: JsonObject) -> JsonObject:
    return {"route_identity": {"build_configuration": {"runtime_identity": identity}}}


def _bundle_with_same_computation(tmp_path: Path, name: str = "thread-bundle") -> Path:
    bundle = tmp_path / name
    bundle.mkdir()
    computation = same_computation(
        environment={
            "OMP_NUM_THREADS": "16",
            "OMP_PROC_BIND": "close",
            "GOMP_CPU_AFFINITY": "0-15",
            "KOKKOS_NUM_THREADS": "16",
            "MKL_DYNAMIC": "FALSE",
            "BLIS_NUM_THREADS": "16",
            "OPENBLAS_NUM_THREADS": "16",
            "OPENBLAS_CORETYPE": "Haswell",
            "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true",
            "UNRELATED_VAR": "ignored",
        },
        argv=["julia", "--threads=16", "-t", "16", "script.jl"],
        child_affinity=list(range(32)),
        engine_reported_threads={"mechanism": "openblas_get_num_threads", "threads": 16},
        roots=(),
    )
    (bundle / "binding.json").write_bytes(canonical_json_bytes({"same_computation": computation}))
    return bundle


def test_should_extract_versions_when_reading_interpreted_and_compiled_bundles(
    tmp_path: Path,
) -> None:
    # Given: an interpreted runtime_identity report (with attestation) and a compiled bundle.
    interpreted_report = _runtime_identity_report(
        {
            "kind": "interpreted_runtime",
            "engine_id": "python_jax",
            "runtime": "python",
            "runtime_version": "3.14.10",
            "packages": [
                {"name": "jax", "version": "0.12.0"},
                {"name": "jaxlib", "version": "0.12.0"},
            ],
            "runtime_attestation": [{"name": "python", "version": "3.14.10"}],
        }
    )
    bundle = tmp_path / "compiled-bundle"
    prep = bundle / "preparation/outputs/report.json"
    prep.parent.mkdir(parents=True)
    prep.write_bytes(
        canonical_json_bytes(
            {
                "producer": {
                    "engine_id": "cpp_hip",
                    "engine_version": "0.1.0",
                    "toolchain": [
                        {"name": "rocm_clang", "version": "24.0.0"},
                        {"name": "hipblaslt", "version": "10.1.0"},
                    ],
                }
            }
        )
    )

    # When: extracting framework versions from recorded, empty, and versionless reports.
    interp = extract_framework_versions(interpreted_report)
    compiled = extract_framework_versions({}, bundle=bundle)
    missing = extract_framework_versions({})
    versionless_engine = extract_framework_versions(
        _runtime_identity_report({"engine_id": "python_jax"})
    )
    versionless_runtime = extract_framework_versions(
        _runtime_identity_report({"runtime": "python", "runtime_version": None, "packages": []})
    )

    # Then: recorded sources emit sorted components and versionless/missing stay not_recorded.
    assert interp["status"] == "recorded"
    assert interp["runtime"] == "python"
    assert interp["runtime_version"] == "3.14.10"
    assert interp["components"] == [
        {"name": "jax", "version": "0.12.0"},
        {"name": "jaxlib", "version": "0.12.0"},
        {"name": "python", "version": "3.14.10"},
    ]
    assert compiled["status"] == "recorded"
    assert compiled["source"] == "bundle:preparation/outputs/report.json"
    assert [
        require_object(item, "item")["name"]
        for item in require_array(compiled["components"], "components")
    ] == ["hipblaslt", "rocm_clang"]
    for absent in (missing, versionless_engine, versionless_runtime):
        assert absent["status"] == "not_recorded"
        assert absent["components"] == []


@pytest.mark.parametrize(
    ("report", "expected_code", "expected_fragment"),
    [
        pytest.param(
            _runtime_identity_report({"packages": [{"name": "jax", "version": None}]}),
            "BENCH_SCHEMA_TYPE",
            "packages[0].version",
            id="null-package-version",
        ),
        pytest.param(
            _runtime_identity_report({"packages": [{"name": "jax"}]}),
            "BENCH_SCHEMA_TYPE",
            "packages[0].version",
            id="missing-package-version",
        ),
        pytest.param(
            _runtime_identity_report({"packages": {"jax": ""}}),
            "BENCH_SCHEMA_TYPE",
            "packages['jax']",
            id="empty-dict-package-version",
        ),
        pytest.param(
            _runtime_identity_report({"packages": 42}),
            "BENCH_FAIR_COMPARISON_VERSIONS",
            "packages must be an object or array",
            id="non-collection-packages",
        ),
        pytest.param(
            {"producer": {"toolchain": [{"name": "rocm_clang", "version": None}]}},
            "BENCH_SCHEMA_TYPE",
            "report.producer.toolchain.toolchain[0].version",
            id="malformed-toolchain-entry",
        ),
    ],
)
def test_should_refuse_malformed_version_metadata_when_extracting_framework_versions(
    report: JsonObject, expected_code: str, expected_fragment: str
) -> None:
    # Given: a report containing malformed package or toolchain version metadata.
    # When: extracting framework versions.
    with pytest.raises(BenchmarkError) as refusal:
        extract_framework_versions(report)

    # Then: malformed entries are refused fail-closed with the exact field named.
    assert refusal.value.code == expected_code
    assert expected_fragment in str(refusal.value)


def test_should_extract_physical_cores_and_same_computation_threads_when_recorded(
    tmp_path: Path,
) -> None:
    # Given: a report with machine cores + CPU set and a binding carrying same_computation controls.
    bundle = _bundle_with_same_computation(tmp_path)
    thread_use = _valid_engine_thread_use()
    report: JsonObject = {
        "machine": {"physical_core_count": 16, "logical_cpu_count": 32},
        "engine_cpu_set": {"cpus": "0-31", "cpu_count": 32, "physical_core_count": 16},
        "engine_thread_use": thread_use,
    }

    # When: extracting compute thread metadata from the report + bundle and from an empty report.
    recorded = extract_compute_threads(report, bundle=bundle)
    unrecorded = extract_compute_threads(None)

    # Then: cores, CPU set, all same_computation thread controls, and observed thread use appear.
    assert recorded["status"] == "recorded"
    assert recorded["machine_physical_core_count"] == _PHYSICAL_CORES
    assert recorded["allocated_cpu_set"] == "0-31"
    assert recorded["all_physical_cores_allocated"] is True
    controls = require_object(recorded["configured_thread_controls"], "controls")
    assert controls["environment"] == [
        {"name": "BLIS_NUM_THREADS", "value": "16"},
        {"name": "GOMP_CPU_AFFINITY", "value": "0-15"},
        {"name": "KOKKOS_NUM_THREADS", "value": "16"},
        {"name": "MKL_DYNAMIC", "value": "FALSE"},
        {"name": "OMP_NUM_THREADS", "value": "16"},
        {"name": "OMP_PROC_BIND", "value": "close"},
        {"name": "OPENBLAS_CORETYPE", "value": "Haswell"},
        {"name": "OPENBLAS_NUM_THREADS", "value": "16"},
        {"name": "XLA_FLAGS", "value": "--xla_cpu_multi_thread_eigen=true"},
    ]
    assert controls["argv"] == ["--threads=16", "-t", "16"]
    assert controls["engine_reported_threads"] == {
        "mechanism": "openblas_get_num_threads",
        "threads": 16,
    }
    assert recorded["observed_engine_thread_use"] == thread_use
    assert unrecorded["status"] == "not_recorded"
    assert unrecorded["configured_thread_controls"] is None
    assert unrecorded["reason"] is not None


@pytest.mark.parametrize(
    ("bundle_mode", "expected_missing"),
    [
        pytest.param("no-bundle", "bundle binding.json same_computation", id="no-bundle"),
        pytest.param("missing-binding", "bundle binding.json same_computation", id="no-binding"),
        pytest.param(
            "missing-same-computation",
            "bundle binding.json same_computation",
            id="no-same-computation",
        ),
    ],
)
def test_should_not_fabricate_empty_thread_controls_when_bundle_metadata_is_absent(
    tmp_path: Path, bundle_mode: str, expected_missing: str
) -> None:
    # Given: a report with machine and engine_cpu_set but missing bundle or same_computation.
    report: JsonObject = {
        "machine": {"physical_core_count": 16, "logical_cpu_count": 32},
        "engine_cpu_set": {"cpus": "0-31", "cpu_count": 32, "physical_core_count": 16},
    }
    bundle: Path | None = None
    if bundle_mode != "no-bundle":
        bundle = tmp_path / bundle_mode
        bundle.mkdir()
        if bundle_mode == "missing-same-computation":
            (bundle / "binding.json").write_bytes(canonical_json_bytes({"other": 1}))

    # When: extracting compute-thread metadata.
    extracted = extract_compute_threads(report, bundle=bundle)

    # Then: configured_thread_controls stays None and status stays not_recorded naming the gap.
    assert extracted["status"] == "not_recorded"
    assert extracted["configured_thread_controls"] is None
    assert expected_missing in str(extracted["reason"])


@pytest.mark.parametrize(
    ("report", "expected_code", "expected_fragment"),
    [
        pytest.param(
            {"engine_thread_use": {}},
            "BENCH_FAIR_COMPARISON_THREADS",
            "engine_thread_use must not be an empty object",
            id="empty-engine-thread-use",
        ),
        pytest.param(
            {"engine_thread_use": {"status": "invented"}},
            "BENCH_FAIR_COMPARISON_THREADS",
            "engine_thread_use.status must be 'observed' or 'unavailable'",
            id="unknown-engine-thread-use-status",
        ),
        pytest.param(
            {"engine_thread_use": {**_valid_engine_thread_use(), "unexpected": 1}},
            "BENCH_SCHEMA_FIELDS",
            "engine_thread_use",
            id="extra-engine-thread-use-field",
        ),
        pytest.param(
            {"engine_thread_use": {**_valid_engine_thread_use(), "basis": "wrong"}},
            "BENCH_FAIR_COMPARISON_THREADS",
            "engine_thread_use.basis differs",
            id="wrong-engine-thread-use-basis",
        ),
        pytest.param(
            {"machine": {"physical_core_count": 0}},
            "BENCH_SCHEMA_TYPE",
            "machine.physical_core_count",
            id="zero-machine-cores",
        ),
        pytest.param(
            {"engine_cpu_set": {"cpus": "", "cpu_count": 16}},
            "BENCH_SCHEMA_TYPE",
            "engine_cpu_set.cpus",
            id="empty-cpu-set-cpus",
        ),
    ],
)
def test_should_refuse_malformed_compute_thread_fields_when_extracting_threads(
    report: JsonObject, expected_code: str, expected_fragment: str
) -> None:
    # Given: a report with a malformed compute-thread field.
    # When: extracting compute-thread metadata.
    with pytest.raises(BenchmarkError) as refusal:
        extract_compute_threads(report)

    # Then: the extractor fails closed with the exact offending field named.
    assert refusal.value.code == expected_code
    assert expected_fragment in str(refusal.value)


def _gpu_device_wide_memory_projection() -> JsonObject:
    return {
        "per_sample": "authenticated_external_observations_in_sample_records",
        "run_status": "succeeded",
        "step_count": 4,
        "route_reading": "graphics_memory",
        "basis": "largest_sampled_value_not_allocation_peak",
        "reading": {
            "status": "observed",
            "scope": GPU_SCOPE,
            "reason": None,
            "attempt_count": 1,
            "failure_count": 0,
            "devices": [
                {
                    "device_identity": "/sys/devices/pci0000:00/0000:c3:00.0",
                    "vram": {
                        "status": "observed",
                        "value_bytes": 250_000_000,
                        "sample_count": 1,
                        "attempt_count": 1,
                        "failure_count": 0,
                        "scope": GPU_SCOPE,
                        "reason": None,
                        "baseline_bytes": 50_000_000,
                        "maximum_delta_bytes": 200_000_000,
                    },
                    "gtt": {
                        "status": "observed",
                        "value_bytes": 40_000_000,
                        "sample_count": 1,
                        "attempt_count": 1,
                        "failure_count": 0,
                        "scope": GPU_SCOPE,
                        "reason": None,
                        "baseline_bytes": 10_000_000,
                        "maximum_delta_bytes": 30_000_000,
                    },
                }
            ],
        },
        "artifact": None,
        "timed_samples_replaced": False,
        "attribution": "visible_device_wide_not_engine_attributed",
    }


def test_should_assemble_four_non_timing_fair_comparison_dimensions_when_extracting_context(
    tmp_path: Path,
) -> None:
    # Given: a GPU report with device-wide memory_observations, preloaded reasons, and bundle.
    preloaded = load_engine_design_reasons(_ROOT)
    bundle = _bundle_with_same_computation(tmp_path)
    report: JsonObject = {
        **_runtime_identity_report(
            {"runtime": "python", "runtime_version": "3.14.10", "packages": {"jax": "0.12.0"}}
        ),
        "machine": {"physical_core_count": 16, "logical_cpu_count": 32},
        "engine_cpu_set": {"cpus": "0-31", "cpu_count": 32, "physical_core_count": 16},
        "memory_observations": _gpu_device_wide_memory_projection(),
    }

    # When: assembling fair-comparison context for the valid report, None, and tainted memory.
    context = extract_fair_comparison_context(
        report, engine_id="python_jax", device_kind="GPU", design_reasons=preloaded, bundle=bundle
    )
    missing = extract_fair_comparison_context(
        None, engine_id="python_jax", device_kind="CPU", design_reasons=preloaded, bundle=None
    )
    with pytest.raises(BenchmarkError) as refusal:
        extract_fair_comparison_context(
            {**report, "steady_step_memory": {"bytes": 1}},
            engine_id="python_jax",
            device_kind="GPU",
            design_reasons=preloaded,
            bundle=bundle,
        )

    # Then: four non-timing dimensions assemble cleanly, GPU stays not_recorded, and tainted fails.
    assert set(context) == {
        "framework_versions",
        "compute_threads",
        "external_memory",
        "design_reasons",
    }
    assert context["design_reasons"] == preloaded["python_jax"]
    assert require_object(context["compute_threads"], "threads")["status"] == "recorded"
    memory = require_object(context["external_memory"], "external_memory")
    assert memory["figures_summed"] is False
    gpu_mem = require_object(memory["gpu_memory"], "gpu")
    assert gpu_mem["status"] == "not_recorded"
    assert GPU_SCOPE in str(gpu_mem["reason"])
    assert "no completed measurement report" in str(
        require_object(require_object(missing["external_memory"], "m")["main_memory"], "mm")[
            "reason"
        ]
    )
    assert refusal.value.code == "BENCH_ENGINE_REPORTED_MEMORY"
    assert "steady_step_memory" in str(refusal.value)


@pytest.mark.parametrize(
    ("fault", "expected_code", "expected_fragment"),
    [
        pytest.param(
            "symlink-parent-dir",
            "BENCH_STATE_ROOT",
            "authentication failed",
            id="symlinked-preparation-dir",
        ),
        pytest.param(
            "symlink-leaf-file",
            "BENCH_FILE_READ",
            "cannot read owned JSON",
            id="symlinked-binding-file",
        ),
        pytest.param(
            "non-canonical-json",
            "BENCH_JSON_CANONICAL",
            "not canonical JSON",
            id="non-canonical-bundle-json",
        ),
    ],
)
def test_should_refuse_symlinked_or_non_canonical_bundle_metadata_when_reading_owned_json(
    tmp_path: Path, fault: str, expected_code: str, expected_fragment: str
) -> None:
    # Given: a bundle with a symlinked dir/leaf or non-canonical JSON.
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_report = outside / "report.json"
    outside_report.write_bytes(canonical_json_bytes({"producer": {"toolchain": []}}))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    if fault == "symlink-parent-dir":
        (bundle / "preparation").symlink_to(outside, target_is_directory=True)
    elif fault == "symlink-leaf-file":
        (bundle / "binding.json").symlink_to(outside_report)
    else:
        (bundle / "binding.json").write_text('{ "same_computation": null }\n', encoding="utf-8")

    # When: extracting metadata through load_owned_json.
    with pytest.raises(BenchmarkError) as refusal:
        if fault == "symlink-parent-dir":
            extract_framework_versions({}, bundle=bundle)
        else:
            extract_compute_threads({}, bundle=bundle)

    # Then: symlink traversal and non-canonical JSON fail closed with exact codes.
    assert refusal.value.code == expected_code
    assert expected_fragment in str(refusal.value)
