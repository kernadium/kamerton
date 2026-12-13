"""External OS and GPU-driver memory observation extraction and refusal controls."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_benchmark.fair_comparison.external_memory import (
    EXTERNAL_MEASUREMENT_ORIGIN,
    extract_external_memory,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.machine.measurement_memory import validate_memory
from kamerton_benchmark.machine.measurement_memory_observer import (
    GPU_SCOPE,
    HIGH_WATER_SCOPE,
    INTERVAL_NS,
    MAIN_SCOPE,
    MEMORY_SCHEMA,
)
from kamerton_benchmark.machine.steady_step_memory import (
    SteadyStepMemoryObserver,
    aggregate_session_memory,
)


def _reading(scope: str, value_bytes: int, *, baseline_bytes: int | None = None) -> JsonObject:
    record: JsonObject = {
        "status": "observed",
        "value_bytes": value_bytes,
        "sample_count": 3,
        "attempt_count": 3,
        "failure_count": 0,
        "scope": scope,
        "reason": None,
    }
    if baseline_bytes is not None:
        record["baseline_bytes"] = baseline_bytes
        record["maximum_delta_bytes"] = value_bytes - baseline_bytes
    return record


def _graphics_reading() -> JsonObject:
    return {
        "status": "observed",
        "scope": GPU_SCOPE,
        "reason": None,
        "attempt_count": 3,
        "failure_count": 0,
        "devices": [
            {
                "device_identity": "/sys/devices/pci0000:00/0000:c3:00.0",
                "vram": _reading(GPU_SCOPE, 500_000_000, baseline_bytes=100_000_000),
                "gtt": _reading(GPU_SCOPE, 200_000_000, baseline_bytes=50_000_000),
            }
        ],
    }


def _memory_projection(route_reading: str, reading: JsonObject) -> JsonObject:
    gpu = route_reading == "graphics_memory"
    return {
        "per_sample": "authenticated_external_observations_in_sample_records",
        "run_status": "succeeded",
        "step_count": 4,
        "route_reading": route_reading,
        "basis": (
            "largest_sampled_value_not_allocation_peak"
            if gpu
            else "kernel_process_high_water_not_concurrent_tree_peak"
        ),
        "reading": reading,
        "artifact": None,
        "timed_samples_replaced": False,
        "attribution": ("visible_device_wide_not_engine_attributed" if gpu else HIGH_WATER_SCOPE),
    }


def _valid_cpu_report() -> JsonObject:
    return {
        "memory_observations": _memory_projection(
            "process_high_water", _reading(HIGH_WATER_SCOPE, 150_000_000)
        )
    }


def _valid_gpu_report() -> JsonObject:
    return {"memory_observations": _memory_projection("graphics_memory", _graphics_reading())}


def _malformed_projection(**overrides: JsonValue) -> JsonObject:
    projection = _memory_projection("graphics_memory", _graphics_reading())
    projection.update(overrides)
    return {"memory_observations": projection}


def test_should_keep_device_wide_gpu_not_recorded_and_cpu_hwm_observed_when_extracting() -> None:
    # Given: a GPU device-wide projection, a CPU HWM projection, an empty report, and None.
    gpu_proj = _valid_gpu_report()
    cpu_proj = _valid_cpu_report()

    # When: extracting external memory disclosures across all four inputs.
    gpu_out = extract_external_memory(gpu_proj, device_kind="GPU")
    cpu_out = extract_external_memory(cpu_proj, device_kind="CPU")
    empty_out = extract_external_memory({}, device_kind="cpu")
    missing_out = extract_external_memory(None, device_kind="gpu")

    # Then: figures are never summed, CPU HWM is observed, and device-wide GPU stays not_recorded.
    for out in (gpu_out, cpu_out, empty_out, missing_out):
        assert "schema" not in out
        assert out["measurement_origin"] == EXTERNAL_MEASUREMENT_ORIGIN
        assert out["figures_summed"] is False
    assert gpu_out["source"] == "memory_observations"
    assert require_object(gpu_out["main_memory"], "gpu main")["status"] == "not_recorded"
    gpu_mem = require_object(gpu_out["gpu_memory"], "gpu mem")
    assert gpu_mem["status"] == "not_recorded"
    assert GPU_SCOPE in str(gpu_mem["reason"])
    assert gpu_mem["graphics_memory"] == _graphics_reading()
    assert require_object(cpu_out["main_memory"], "cpu main")["status"] == "observed"
    assert require_object(cpu_out["gpu_memory"], "cpu gpu")["status"] == "not_applicable"
    assert require_object(empty_out["main_memory"], "empty main")["status"] == "not_recorded"
    assert require_object(empty_out["gpu_memory"], "empty gpu")["status"] == "not_applicable"
    assert missing_out["source"] is None
    assert "no completed measurement report" in str(
        require_object(missing_out["main_memory"], "missing main")["reason"]
    )
    assert "no completed measurement report" in str(
        require_object(missing_out["gpu_memory"], "missing gpu")["reason"]
    )


def test_should_keep_unavailable_external_counters_not_recorded_when_status_is_unknown() -> None:
    # Given: a GPU projection whose external graphics reading is a schema-valid unavailable record.
    report: JsonObject = {
        "memory_observations": _memory_projection(
            "graphics_memory",
            {"status": "unknown", "reason": "external_memory_observation_not_available"},
        )
    }

    # When: extracting the external memory disclosure.
    extracted = extract_external_memory(report, device_kind="gpu")

    # Then: GPU memory stays not_recorded carrying the exact unavailable reason.
    gpu = require_object(extracted["gpu_memory"], "gpu memory")
    assert gpu["status"] == "not_recorded"
    assert gpu["reason"] == "external_memory_observation_not_available"


def test_should_refuse_compact_graphics_placeholder_when_validating_full_memory_sidecar() -> None:
    # Given: a complete 9-field harness memory sidecar with a 2-field graphics placeholder.
    sidecar: JsonObject = {
        "schema": MEMORY_SCHEMA,
        "basis": "largest_sampled_value_not_allocation_peak",
        "interval_ns": INTERVAL_NS,
        "final_poll_attempted": True,
        "observer_counter_read_cpu_ns": 1000,
        "main_memory": _reading(MAIN_SCOPE, 120_000_000),
        "process_high_water": _reading(HIGH_WATER_SCOPE, 150_000_000),
        "graphics_memory": {"status": "unknown", "reason": "invocation_not_started"},
        "perturbation": "in_window_observer_unqualified_no_subtraction",
    }

    # When: validating the full sidecar document through validate_memory.
    with pytest.raises(BenchmarkError) as refusal:
        validate_memory(sidecar)

    # Then: validate_memory still demands the full 6-field graphics shape.
    assert refusal.value.code == "BENCH_SCHEMA_FIELDS"
    assert "graphics" in str(refusal.value)


@pytest.mark.parametrize(
    ("base_factory", "device_kind", "forbidden_key"),
    [
        pytest.param(_valid_cpu_report, "cpu", "steady_step_memory", id="cpu-steady-step-memory"),
        pytest.param(_valid_gpu_report, "gpu", "steady_step_memory", id="gpu-steady-step-memory"),
        pytest.param(_valid_gpu_report, "gpu", "engine_reported_memory", id="gpu-engine-reported"),
        pytest.param(_valid_cpu_report, "cpu", "memory_in_use_bytes", id="cpu-in-use-bytes"),
        pytest.param(
            _valid_gpu_report, "gpu", "memory_reserved_only_bytes", id="gpu-reserved-only-bytes"
        ),
        pytest.param(
            _valid_gpu_report,
            "gpu",
            "total_runtime_footprint_bytes",
            id="gpu-total-runtime-footprint-bytes",
        ),
        pytest.param(_valid_gpu_report, "gpu", "allocator_basis", id="gpu-allocator-basis"),
        pytest.param(_valid_gpu_report, "gpu", "custom_unlisted_peak_bytes", id="gpu-allowlist"),
        pytest.param(dict, "gpu", "steady_step_memory", id="empty-steady-step-memory"),
    ],
)
def test_should_refuse_engine_reported_memory_fields_when_planted_beside_valid_report(
    base_factory: Callable[[], JsonObject], device_kind: str, forbidden_key: str
) -> None:
    # Given: an otherwise valid external-memory report with one forbidden engine-reported key.
    report: JsonObject = dict(base_factory())
    assert extract_external_memory(report, device_kind=device_kind)["figures_summed"] is False
    report[forbidden_key] = {"bytes": 1024}

    # When: extracting external memory from the tainted report.
    with pytest.raises(BenchmarkError) as refusal:
        extract_external_memory(report, device_kind=device_kind)

    # Then: extraction fails closed with BENCH_ENGINE_REPORTED_MEMORY naming the forbidden field.
    assert refusal.value.code == "BENCH_ENGINE_REPORTED_MEMORY"
    assert forbidden_key in str(refusal.value)


def _bad_graphics_delta() -> JsonObject:
    graphics = _graphics_reading()
    first = require_object(require_array(graphics["devices"], "devices")[0], "device")
    require_object(first["vram"], "vram")["maximum_delta_bytes"] = 1
    return graphics


@pytest.mark.parametrize(
    ("report", "device_kind", "expected_code", "expected_fragment"),
    [
        pytest.param(
            {},
            "tpu",
            "BENCH_EXTERNAL_MEMORY",
            "device kind must be cpu or gpu",
            id="unknown-device-kind",
        ),
        pytest.param(
            {"memory_observations": "malformed"},
            "gpu",
            "BENCH_SCHEMA_TYPE",
            "memory_observations must be an object",
            id="non-object-memory-observations",
        ),
        pytest.param(
            _malformed_projection(extra_field=True),
            "gpu",
            "BENCH_SCHEMA_FIELDS",
            "memory_observations",
            id="extra-memory-observations-field",
        ),
        pytest.param(
            _malformed_projection(route_reading="bogus"),
            "gpu",
            "BENCH_EXTERNAL_MEMORY",
            "memory_observations.route_reading 'bogus'",
            id="bad-route-reading",
        ),
        pytest.param(
            _malformed_projection(basis="kernel_process_high_water_not_concurrent_tree_peak"),
            "gpu",
            "BENCH_EXTERNAL_MEMORY",
            "memory_observations.basis must be 'largest_sampled_value_not_allocation_peak'",
            id="mismatched-projection-basis",
        ),
        pytest.param(
            _malformed_projection(attribution=HIGH_WATER_SCOPE),
            "gpu",
            "BENCH_EXTERNAL_MEMORY",
            "memory_observations.attribution must be 'visible_device_wide_not_engine_attributed'",
            id="mismatched-projection-attribution",
        ),
        pytest.param(
            _malformed_projection(timed_samples_replaced=True),
            "gpu",
            "BENCH_EXTERNAL_MEMORY",
            "memory_observations.timed_samples_replaced must be false",
            id="replaced-timed-samples",
        ),
        pytest.param(
            _valid_gpu_report(),
            "cpu",
            "BENCH_EXTERNAL_MEMORY",
            "CPU route memory_observations must not carry graphics_memory",
            id="cpu-route-with-graphics-projection",
        ),
        pytest.param(
            {
                "memory_observations": _memory_projection(
                    "process_high_water", {"status": "observed", "value_bytes": 123}
                )
            },
            "gpu",
            "BENCH_SCHEMA_FIELDS",
            "memory reading",
            id="malformed-projected-reading",
        ),
        pytest.param(
            {"memory_observations": _memory_projection("graphics_memory", _bad_graphics_delta())},
            "gpu",
            "BENCH_MEMORY_RECORD",
            "device memory baseline delta differs",
            id="bad-graphics-baseline-delta",
        ),
        pytest.param(
            {
                "memory_observations": _memory_projection(
                    "process_high_water", {"status": "unknown", "reason": "invented_reason"}
                )
            },
            "cpu",
            "BENCH_MEMORY_RECORD",
            "unavailable memory reading is malformed",
            id="invented-unavailable-reason",
        ),
    ],
)
def test_should_refuse_malformed_external_memory_when_extracting_from_report(
    report: JsonObject, device_kind: str, expected_code: str, expected_fragment: str
) -> None:
    # Given: a measurement report with a malformed or mismatched external memory projection.
    # When: extracting the external memory disclosure.
    with pytest.raises(BenchmarkError) as refusal:
        extract_external_memory(report, device_kind=device_kind)

    # Then: extraction fails closed naming the exact code and offending field.
    assert refusal.value.code == expected_code
    assert expected_fragment in str(refusal.value)


def _real_producer_steady_report(proc_root: Path, *, gpu: bool) -> JsonObject:
    sessions: list[JsonObject] = []
    for index, (vmhwm_kb, vram_mib, gtt_mib) in enumerate(((128_000, 512, 64), (132_000, 640, 32))):
        pid = 8100 + index
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir(parents=True, exist_ok=True)
        (pid_dir / "clear_refs").write_text("", encoding="ascii")
        (pid_dir / "status").write_text(
            f"Name:\tengine\nVmHWM:\t{vmhwm_kb:8d} kB\n", encoding="ascii"
        )
        fdinfo_dir = pid_dir / "fdinfo"
        fdinfo_dir.mkdir(exist_ok=True)
        if gpu:
            (fdinfo_dir / "4").write_text(
                f"drm-client-id:\t{pid}\n"
                f"drm-memory-vram:\t{vram_mib} MiB\n"
                f"drm-memory-gtt:\t{gtt_mib} MiB\n",
                encoding="ascii",
            )
        observer = SteadyStepMemoryObserver(observe_gpu=gpu, proc_root=proc_root)
        observer.begin_measured_run({pid})
        observer.poll_measured_run({pid})
        observer.end_measured_run({pid})
        sessions.append(observer.document())
    return {"external_memory": aggregate_session_memory(sessions, is_gpu_route=gpu)}


def test_should_extract_steady_step_external_memory_when_real_producer_writes_it(
    tmp_path: Path,
) -> None:
    # Given: real SteadyStepMemoryObserver + aggregate_session_memory documents on CPU and GPU
    cpu_report = _real_producer_steady_report(tmp_path / "cpu-proc", gpu=False)
    gpu_report = _real_producer_steady_report(tmp_path / "gpu-proc", gpu=True)

    # When: extracting steady-step per-process external_memory on CPU and GPU routes
    cpu_out = extract_external_memory(cpu_report, device_kind="cpu")
    gpu_out = extract_external_memory(gpu_report, device_kind="gpu")

    # Then: CPU main is observed with GPU not_applicable; GPU main AND per-process GPU are observed
    assert cpu_out["source"] == "external_memory"
    assert require_object(cpu_out["main_memory"], "cpu main")["status"] == "observed"
    assert require_object(cpu_out["gpu_memory"], "cpu gpu")["status"] == "not_applicable"
    assert gpu_out["source"] == "external_memory"
    assert require_object(gpu_out["main_memory"], "gpu main")["status"] == "observed"
    gpu_section = require_object(gpu_out["gpu_memory"], "gpu gpu")
    assert gpu_section["status"] == "observed"
    graphics = require_object(gpu_section["graphics_memory"], "graphics_memory")
    assert graphics["vram_bytes"] == 640 * 1024**2
    assert graphics["gtt_bytes"] == 32 * 1024**2
    assert graphics["value_bytes"] == (640 + 32) * 1024**2
    assert graphics["final_poll_attempted"] is True
    assert graphics["client_ids_deduplicated"] is True

    # And: unknown steady-step documents fail closed to not_recorded preserving reasons
    unknown_steady = _real_producer_steady_report(tmp_path / "unk-proc", gpu=True)
    em_unk = require_object(unknown_steady["external_memory"], "em")
    require_object(em_unk["main_memory"], "mm").update(
        status="unknown",
        value_bytes=None,
        per_session_bytes=[None, None],
        clear_refs_reset_applied=False,
        sample_count=0,
        reason="clear_refs_unavailable",
    )
    require_object(em_unk["gpu_memory"], "gm").update(
        status="unknown",
        value_bytes=None,
        vram_bytes=None,
        gtt_bytes=None,
        per_session_bytes=[None, None],
        final_poll_attempted=False,
        sample_count=0,
        reason="fdinfo_unavailable",
    )
    unk_out = extract_external_memory(unknown_steady, device_kind="gpu")
    assert require_object(unk_out["main_memory"], "unk main")["status"] == "not_recorded"
    assert require_object(unk_out["main_memory"], "unk main")["reason"] == "clear_refs_unavailable"
    assert require_object(unk_out["gpu_memory"], "unk gpu")["status"] == "not_recorded"
    assert require_object(unk_out["gpu_memory"], "unk gpu")["reason"] == "fdinfo_unavailable"

    # And: tampered steady-step external_memory fails closed
    bad_cpu_gpu = _real_producer_steady_report(tmp_path / "bad-cg", gpu=True)
    with pytest.raises(BenchmarkError) as err_cg:
        extract_external_memory(bad_cpu_gpu, device_kind="cpu")
    assert err_cg.value.code == "BENCH_EXTERNAL_MEMORY"
    assert "must not carry gpu_memory" in str(err_cg.value)

    no_reset = _real_producer_steady_report(tmp_path / "bad-nr", gpu=False)
    require_object(require_object(no_reset["external_memory"], "em")["main_memory"], "mm")[
        "clear_refs_reset_applied"
    ] = False
    with pytest.raises(BenchmarkError) as err_nr:
        extract_external_memory(no_reset, device_kind="cpu")
    assert err_nr.value.code == "BENCH_EXTERNAL_MEMORY"
    assert "clear_refs_reset_applied" in str(err_nr.value)

    no_final_poll = _real_producer_steady_report(tmp_path / "bad-fp", gpu=True)
    require_object(require_object(no_final_poll["external_memory"], "em")["gpu_memory"], "gm")[
        "final_poll_attempted"
    ] = False
    with pytest.raises(BenchmarkError) as err_fp:
        extract_external_memory(no_final_poll, device_kind="gpu")
    assert err_fp.value.code == "BENCH_EXTERNAL_MEMORY"
    assert "final_poll_attempted" in str(err_fp.value)

    bad_sum = _real_producer_steady_report(tmp_path / "bad-sum", gpu=True)
    require_object(require_object(bad_sum["external_memory"], "em")["gpu_memory"], "gm")[
        "gtt_bytes"
    ] = 1
    with pytest.raises(BenchmarkError) as err_sum:
        extract_external_memory(bad_sum, device_kind="gpu")
    assert err_sum.value.code == "BENCH_EXTERNAL_MEMORY"
    assert "vram_bytes + gtt_bytes" in str(err_sum.value)
