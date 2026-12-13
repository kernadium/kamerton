"""Synthetic kernel-file memory observations, not measured engine memory or qualification."""

from __future__ import annotations

import copy
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_memory as memory
from kamerton_benchmark.machine import measurement_memory_observer as observer
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.models import WORKER_RESPONSE_SCHEMA

_OBSERVED_SAMPLES = 2


@pytest.fixture(autouse=True)
def _private_gpu_lease(tmp_path: Path) -> Iterator[None]:
    gpu_lock = tmp_path / "memory-gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("memory-unit-test", lock_path=gpu_lock):
        yield


def _sampler(tmp_path: Path) -> observer.MemorySampler:
    (tmp_path / "proc").mkdir(exist_ok=True)
    (tmp_path / "sys/class/drm").mkdir(parents=True, exist_ok=True)
    return observer.MemorySampler(tmp_path / "proc", tmp_path / "sys")


def test_should_record_sampled_maxima_when_external_process_and_device_counters_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: owned RSS counters and prelaunch device-wide VRAM/GTT baselines.
    counter = tmp_path / "sys/class/drm/card0/device/mem_info_vram_used"
    counter.parent.mkdir(parents=True)
    counter.write_text("1234")
    (counter.parent / "mem_info_gtt_used").write_text("2000")
    sampler = _sampler(tmp_path)
    for pid, rss in ((11, 2), (12, 3), (99, 100)):
        directory = tmp_path / "proc" / str(pid)
        directory.mkdir()
        (directory / "status").write_text(f"VmRSS:\t{rss} kB\nVmHWM:\t{rss + 1} kB\n")
    ticks = iter((0, observer.INTERVAL_NS // 2, observer.INTERVAL_NS))
    monkeypatch.setattr(time, "monotonic_ns", lambda: next(ticks))

    # When: counters change across one skipped poll and one admitted poll.
    sampler.poll({11, 12})
    (tmp_path / "proc/11/status").write_text("VmRSS:\t9 kB\nVmHWM:\t11 kB\n")
    counter.write_text("5678")
    (counter.parent / "mem_info_gtt_used").write_text("9000")
    sampler.poll({11, 12})
    sampler.poll({11, 12})
    observed = sampler.finish()

    # Then: only owned RSS is summed; maxima stay explicitly sampled and device-wide.
    memory.validate_memory(observed)
    main = require_object(observed["main_memory"], "main")
    graphics = require_object(observed["graphics_memory"], "graphics")
    assert main["value_bytes"] == 12 * 1024 and main["sample_count"] == _OBSERVED_SAMPLES
    assert graphics["status"] == "observed"
    device = require_object(require_array(graphics["devices"], "devices")[0], "device")
    assert device["device_identity"] == str(counter.parent)
    assert (
        require_object(device["vram"], "vram")["maximum_delta_bytes"],
        require_object(device["gtt"], "gtt")["maximum_delta_bytes"],
    ) == (4444, 7000)
    assert require_object(observed["process_high_water"], "HWM")["value_bytes"] == 11 * 1024
    assert observed["basis"] == "largest_sampled_value_not_allocation_peak"


def test_should_keep_unknown_values_null_when_external_counters_are_absent(tmp_path: Path) -> None:
    # Given: readable empty kernel fixture roots, without a live owned process or GPU counter.
    sampler = _sampler(tmp_path)

    # When: the actual external reader attempts its samples.
    sampler.poll({11})
    observed = sampler.finish()

    # Then: unavailable readings are reasoned unknowns, not zero-byte measurements.
    memory.validate_memory(observed)
    main = require_object(observed["main_memory"], "main")
    graphics = require_object(observed["graphics_memory"], "graphics")
    assert main["status"] == "unknown" and main["value_bytes"] is None
    assert main["reason"] == "no_readable_sample"
    assert main["attempt_count"] == main["failure_count"] == 0
    assert graphics["status"] == "unknown" and graphics["devices"] == []


@pytest.mark.parametrize(
    "counter",
    [
        pytest.param("VmRSS: -1 kB\n", id="negative-rss"),
        pytest.param("VmRSS: 1 MB\n", id="wrong-unit"),
        pytest.param("VmRSS: 1 kB\nVmRSS: 2 kB\n", id="duplicate-counter"),
        pytest.param("VmRSS: no kB\n", id="noninteger-counter"),
        pytest.param("State:\n", id="truncated-process-status"),
    ],
)
def test_should_record_unknown_when_owned_memory_counter_is_invalid(
    tmp_path: Path, counter: str
) -> None:
    # Given: a malformed owned-process counter under a genuine fixture directory.
    sampler = _sampler(tmp_path)
    (tmp_path / "proc/11").mkdir()
    (tmp_path / "proc/11/status").write_text(counter)
    (tmp_path / "proc/11/stat").write_text("11 (TEST_ONLY nonexiting) R 1 1 1 0 0 0\n")

    # When: the external counter parser attempts observation.
    sampler.poll({11})
    observed = sampler.finish()

    # Then: the parser preserves an unavailable reading and its actual failure reason.
    memory.validate_memory(observed)
    assert (
        require_object(observed["main_memory"], "main")["reason"]
        == "owned_process_memory_sample_incomplete"
    )
    assert require_object(observed["main_memory"], "main")["value_bytes"] is None


@pytest.mark.parametrize(
    "field,value,message",
    [
        pytest.param(
            "value_bytes", 0, "unknown memory fabricated a value", id="unknown-is-not-zero"
        ),
        pytest.param("sample_count", 1, "memory coverage differs", id="unknown-has-no-samples"),
        pytest.param(
            "scope",
            "exact_allocation_peak",
            "memory scope or reason differs",
            id="false-exact-scope",
        ),
        pytest.param("reason", None, "unknown memory lacks a reason", id="unknown-needs-reason"),
    ],
)
def test_should_refuse_fabricated_memory_when_retained_unknown_reading_is_changed(
    tmp_path: Path, field: str, value: JsonValue, message: str
) -> None:
    # Given: a valid unavailable memory observation with one altered retained reading.
    observed = _sampler(tmp_path).finish()
    require_object(observed["main_memory"], "main")[field] = value

    # When: hardware-free replay validates its domains and scope.
    with pytest.raises(BenchmarkError, match=message):
        memory.validate_memory(observed)

    # Then: malformed evidence never becomes an observed memory quantity.
    assert require_object(observed["main_memory"], "main")["status"] == "unknown"


def test_should_authenticate_memory_sidecar_when_existing_record_joins_are_replayed(
    tmp_path: Path,
) -> None:
    # Given: a canonical harness-owned sidecar and its existing file-record identity.
    sampler = _sampler(tmp_path)
    sample = tmp_path / "samples/one"
    sample.mkdir(parents=True)
    observation = sampler.finish()
    path = memory.memory_path(tmp_path, sample)
    path.parent.mkdir()
    path.write_bytes(canonical_json_bytes(observation))
    (sample / "worker-response.json").write_bytes(
        canonical_json_bytes({"schema": WORKER_RESPONSE_SCHEMA, "memory_observation": observation})
    )
    retained = memory.memory_record(tmp_path, sample)

    # When: replay joins those exact bytes through the existing record reader.
    memory.verify_memory_record(tmp_path, sample, retained)

    # Then: the artifact identity and actual unknown observation are both retained.
    assert retained is not None and retained["artifact"] is not None
    assert (
        require_object(retained["observation"], "observation")["basis"]
        == "largest_sampled_value_not_allocation_peak"
    )


def test_should_reject_changed_sidecar_when_retained_memory_identity_is_not_refreshed(
    tmp_path: Path,
) -> None:
    # Given: a valid sidecar binding whose observation bytes are later altered.
    sampler = _sampler(tmp_path)
    sample = tmp_path / "samples/one"
    sample.mkdir(parents=True)
    path = memory.memory_path(tmp_path, sample)
    path.parent.mkdir()
    original = sampler.finish()
    path.write_bytes(canonical_json_bytes(original))
    (sample / "worker-response.json").write_bytes(
        canonical_json_bytes({"schema": WORKER_RESPONSE_SCHEMA, "memory_observation": original})
    )
    retained = memory.memory_record(tmp_path, sample)
    changed = copy.deepcopy(original)
    require_object(changed["main_memory"], "main")["reason"] = "different_probe_failure"
    path.write_bytes(canonical_json_bytes(changed))

    # When: the existing durable record is replayed against changed canonical bytes.
    with pytest.raises(BenchmarkError, match="memory") as caught:
        memory.verify_memory_record(tmp_path, sample, retained)

    # Then: a valid-looking substitute observation still fails its exact artifact join.
    assert caught.value.code == "BENCH_MEMORY_RECORD"


def test_should_leave_historical_memory_missing_when_no_sidecar_was_recorded(
    tmp_path: Path,
) -> None:
    # Given: a historical sample directory without observer evidence.
    sample = tmp_path / "sample"
    sample.mkdir()

    # When: the existing record integration looks for actual retained observations.
    observed = memory.memory_record(tmp_path, sample)

    # Then: absence stays absent, with no fabricated probe or rewritten history.
    assert observed is None and list(sample.iterdir()) == []


@pytest.mark.parametrize(
    "launch_status,reason",
    [
        pytest.param("not_started", "invocation_not_started", id="no-launch-exchange"),
        pytest.param(
            "unknown", "external_memory_observation_not_available", id="observer-did-not-return"
        ),
    ],
)
def test_should_record_memory_unavailability_when_a_failed_sample_has_no_sidecar(
    tmp_path: Path,
    launch_status: str,
    reason: str,
) -> None:
    # Given: an actual failed-sample custody classification, with no memory sidecar returned.
    sample = tmp_path / "sample"
    sample.mkdir()
    record: JsonObject = {
        "memory": memory.unavailable_memory_record(launch_status),
        "launch_status": launch_status,
    }

    # When: replay checks the explicit unavailable observation against its launch classification.
    memory.verify_sample_memory(tmp_path, sample, record)

    # Then: unavailable memory is unknown for the actual cause, not zero or missing implementation.
    assert record["memory"] == {"status": "unknown", "reason": reason}
    assert not (sample / "memory.json").exists()


@pytest.mark.parametrize(
    "status,response",
    [
        pytest.param("succeeded", None, id="successful-sample-needs-observation"),
        pytest.param("failed", {"memory_observation": {}}, id="returned-observation-needs-sidecar"),
    ],
)
def test_should_refuse_missing_memory_when_success_or_worker_bytes_require_a_sidecar(
    tmp_path: Path,
    status: str,
    response: JsonObject | None,
) -> None:
    # Given: unavailable memory planted in place of evidence that success or the worker requires.
    sample = tmp_path / "sample"
    sample.mkdir()
    record: JsonObject = {
        "status": status,
        "worker_response": response,
        "launch_status": "terminal_response",
        "memory": memory.unavailable_memory_record("terminal_response"),
    }

    # When: the ordinary sample-memory join verifies the absent sidecar.
    with pytest.raises(
        BenchmarkError, match="memory sidecar identity or readings differ"
    ) as caught:
        memory.verify_sample_memory(tmp_path, sample, record)

    # Then: failure custody cannot erase an observation or stand in for successful custody.
    assert caught.value.code == "BENCH_MEMORY_RECORD"
