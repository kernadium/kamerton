"""One fastest possible time per forward pass per task, from measured compute and memory limits."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from kamerton_benchmark.hardware_limits.task_limits import (
    SELECTION_SCHEMA,
    DeviceLimits,
    forward_work,
    load_device_limits,
    task_limit,
)
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.hardware_limits.work_model.model_types import FloatFormat, MatrixFormat
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes

# The frozen benchmark network 1 (workload_profile.py): 8,473,600 parameters.
_NETWORK_1: JsonObject = {
    "input_width": 32,
    "model_width": 512,
    "intermediate_width": 1376,
    "block_count": 4,
    "output_width": 1,
    "output_bias": False,
}
# The frozen benchmark network 2: 75,535,872 parameters, 151 MB in BF16.
_NETWORK_2: JsonObject = {
    **_NETWORK_1,
    "model_width": 768,
    "intermediate_width": 2048,
    "block_count": 16,
}
# Read: CPUs 16-31 share one 32 MiB L3 (/sys/devices/system/cpu/cpu16/cache/index3).
_L3_BYTES = 32 << 20


def _rung(
    operand: FloatFormat, rates: tuple[float, float], working_set: int, report: str
) -> MeasuredRung:
    """One verified probe run: its matrix rate, its copy bandwidth and the copy's working set."""
    return MeasuredRung(
        "a" * 64,
        "openblas",
        report * 64,
        MatrixFormat(operand, "fp32", "fp32"),
        (4096, 4096, 4096),
        rates[0],
        rates[1],
        working_set,
        "test-cpu-identity",
        power_profile="performance",
        power_policy_sha256="1" * 64,
        cache_bytes=_L3_BYTES,
    )


def test_should_count_the_matrix_work_and_the_bf16_weights_when_network_1_runs_batch_1() -> None:
    # Given: network 1 at batch 1 with BF16 operands.
    # When: its forward work is counted.
    work = forward_work(_NETWORK_1, 1, "bf16")

    # Then: two operations per multiply-add, and every parameter once in two bytes.
    assert work.operations == 2 * (32 * 512 + 4 * 3 * 512 * 1376 + 512)
    assert work.moved_bytes == 8_473_600 * 2 + 32 * 4 + 1 * 2


_CACHE_COPY = _rung("bf16", (1e12, 4e11), 16 << 20, "c")
_MEMORY_COPY = _rung("bf16", (2e12, 1e11), 4 * _L3_BYTES, "d")


@pytest.mark.parametrize(
    ("batch", "rungs", "bound_by", "level"),
    [
        pytest.param(1, (_CACHE_COPY, _MEMORY_COPY), "cache bandwidth", "cache", id="in-cache"),
        pytest.param(
            16384, (_CACHE_COPY, _MEMORY_COPY), "compute", "cache", id="large-batch-compute"
        ),
    ],
)
def test_should_take_the_larger_time_and_name_its_resource_when_both_limits_are_measured(
    batch: int, rungs: tuple[MeasuredRung, ...], bound_by: str, level: str
) -> None:
    # Given: a device with a measured BF16 peak and copies within and beyond its cache.
    limits = DeviceLimits("CPU", rungs)

    # When: network 1's limit is derived at this batch.
    work = forward_work(_NETWORK_1, batch, "bf16")
    limit = task_limit(work, limits)

    # Then: the limit is the larger of the two times at the level the bytes fit in.
    compute, memory = limit["compute"], limit["memory"]
    assert isinstance(compute, dict) and isinstance(memory, dict)
    bandwidth = _CACHE_COPY.memory_bytes_per_second
    expected = max(
        Decimal(work.operations) / Decimal(_MEMORY_COPY.operations_per_second),
        Decimal(work.moved_bytes) / Decimal(bandwidth),
    )
    assert (limit["status"], limit["bound_by"], memory["level"]) == ("measured", bound_by, level)
    assert Decimal(str(limit["seconds"])) == expected


def test_should_give_a_partial_limit_when_the_operand_format_peak_is_not_measured() -> None:
    # Given: a CPU whose BLAS has no BF16 multiply, so only FP32 and copies were measured.
    limits = DeviceLimits("CPU", (_rung("fp32", (1e12, 1e11), 4 * _L3_BYTES, "e"),))

    # When: network 2's BF16 limit, whose weights exceed the cache, is derived.
    limit = task_limit(forward_work(_NETWORK_2, 1, "bf16"), limits)

    # Then: the FP32 rate is never used for BF16; the memory time stands alone, labelled partial.
    compute = limit["compute"]
    assert isinstance(compute, dict)
    assert (limit["status"], limit["bound_by"], compute["status"]) == (
        "partial",
        "memory bandwidth",
        "not_measured",
    )


def test_should_not_use_a_memory_copy_when_the_task_fits_in_the_cache() -> None:
    # Given: a CPU with only a copy measured beyond its last-level cache.
    limits = DeviceLimits("CPU", (_MEMORY_COPY,))

    # When: network 1 at batch 1, whose 16.9 MB of BF16 weights fit in the 32 MiB L3, is derived.
    limit = task_limit(forward_work(_NETWORK_1, 1, "bf16"), limits)

    # Then: the slower memory bandwidth is not substituted; that term is not measured.
    memory = limit["memory"]
    assert isinstance(memory, dict)
    assert (memory["level"], memory["status"], limit["bound_by"]) == (
        "cache",
        "not_measured",
        "compute",
    )


def test_should_refuse_a_device_when_its_runs_come_from_different_contexts() -> None:
    # Given: two runs of different machine contexts.
    other = MeasuredRung(
        "f" * 64,
        "openblas",
        "e" * 64,
        MatrixFormat("bf16", "fp32", "fp32"),
        (4096, 4096, 4096),
        1e12,
        1e11,
        4 * _L3_BYTES,
        "test-cpu-identity",
        power_profile="performance",
        power_policy_sha256="1" * 64,
        cache_bytes=_L3_BYTES,
    )

    # When: they are combined into one device's limits.
    with pytest.raises(BenchmarkError) as refusal:
        DeviceLimits("CPU", (_MEMORY_COPY, other))

    # Then: one device's limit never mixes contexts.
    assert refusal.value.code == "BENCH_HARDWARE_LIMIT"


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param(
            {"schema": "kamerton.hardware-limit-selection/v0", "devices": {}}, id="version"
        ),
        pytest.param({"schema": SELECTION_SCHEMA, "devices": {"NPU": []}}, id="unknown-device"),
        pytest.param({"schema": SELECTION_SCHEMA, "devices": {"CPU": []}}, id="no-reports"),
    ],
)
def test_should_refuse_a_selection_when_it_is_not_one_verified_device_set(
    tmp_path: Path, selection: JsonObject
) -> None:
    # Given: a hardware-limit selection of another version, device or no reports.
    path = tmp_path / "selection.json"
    path.write_bytes(canonical_json_bytes(selection))

    # When: it is loaded.
    with pytest.raises(BenchmarkError) as refusal:
        load_device_limits(tmp_path, path)

    # Then: no limit is derived from it.
    assert refusal.value.code == "BENCH_HARDWARE_LIMIT"
