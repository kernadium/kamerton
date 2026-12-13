"""Synthetic Linux counter boundaries; no device probes or sampler qualification."""

from __future__ import annotations

import time
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import pytest
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.supervision import process_supervision as supervision

_FULL_UTILIZATION_BASIS_POINTS = 10000
_EXPECTED_CPU_NS = 500_000_000
_EXPECTED_WALL_NS = 1_000_000_000
_EXPECTED_POLL_CPU_NS = 50
_COUNTER_BYTE_BOUND = 65_536
_DEVICE_BOUND = 32
_COUNTER_HISTORY_BOUND = 64
_MINIMUM_GPU_SAMPLES = 2


@pytest.fixture(autouse=True)
def _private_gpu_lease(tmp_path: Path) -> Iterator[None]:
    gpu_lock = tmp_path / "utilization-gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("utilization-unit-test", lock_path=gpu_lock):
        yield


def synthetic_sampler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, capacity: Fraction | None = Fraction(1, 2)
) -> tuple[supervision.UtilizationSampler, list[int]]:
    clock = [0]
    cpu = iter((100, 500_000_100))
    poll_clock = iter((10, 30, 50, 80, 100, 140))
    monkeypatch.setattr(supervision, "effective_cpu_capacity", lambda: ((3, 7), capacity))
    monkeypatch.setattr(supervision, "_children_cpu_ns", lambda: next(cpu))
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock[0])
    monkeypatch.setattr(time, "process_time_ns", lambda: next(poll_clock))
    return supervision.UtilizationSampler(sys_root=tmp_path), clock


def test_should_normalize_joined_tree_cpu_when_effective_quota_is_fractional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two allowed cores, half-core quota, and synthetic joined-tree CPU counters.
    sampler, clock = synthetic_sampler(monkeypatch, tmp_path)
    clock[0] = _EXPECTED_WALL_NS
    sampler.owned_root_reaped()
    # When: the complete invocation's diagnostics are finalized after its children join.
    result = sampler.finish()
    # Then: normalization uses the quota, not host core count, and missing GPU is not zero.
    assert result["cpu_status"] == "observed"
    assert result["cpu_total_status"] == "unassessable"
    assert (
        result["cpu_basis_points_scope"] == "wait_accounted_fraction_not_complete_tree_utilization"
    )
    assert result["cpu_basis_points"] == _FULL_UTILIZATION_BASIS_POINTS
    assert (
        result["process_tree_cpu_ns"] == _EXPECTED_CPU_NS and result["wall_ns"] == _EXPECTED_WALL_NS
    )
    assert result["affinity"] == [3, 7] and result["effective_cpu_ratio"] == "1/2"
    assert result["gpu_status"] == "unassessable" and result["gpu_counters"] == []
    assert result["measurement_claim"] == "none" and result["publication_eligible"] is False


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("missing", id="missing"),
        pytest.param("backwards", id="backwards"),
        pytest.param("capacity_changed", id="capacity_changed"),
        pytest.param("capacity_none", id="capacity_none"),
        pytest.param("zero_wall", id="zero_wall"),
        pytest.param("short_window", id="short_window"),
        pytest.param("no_child", id="no_child"),
    ],
)
def test_should_keep_cpu_unassessable_when_counter_or_denominator_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # Given: synthetic initial CPU counters and an unavailable denominator or faulty completion.
    sampler, clock = synthetic_sampler(
        monkeypatch, tmp_path, capacity=None if failure == "capacity_none" else Fraction(1, 2)
    )
    clock[0] = (
        0 if failure == "zero_wall" else 1000 if failure == "short_window" else _EXPECTED_WALL_NS
    )
    if failure != "no_child":
        sampler.owned_root_reaped()
    if failure in {"missing", "backwards"}:
        monkeypatch.setattr(
            supervision, "_children_cpu_ns", lambda: None if failure == "missing" else 99
        )
    elif failure == "capacity_changed":
        monkeypatch.setattr(supervision, "effective_cpu_capacity", lambda: ((3,), Fraction(1)))
    elif failure == "capacity_none":
        monkeypatch.setattr(supervision, "effective_cpu_capacity", lambda: ((3, 7), None))
    # When: diagnostics are finalized without changing any engine outcome.
    result = sampler.finish()
    # Then: absence/race is not fabricated as zero or a valid utilization percentage.
    assert result["cpu_status"] == "unassessable" and result["cpu_basis_points"] is None


@pytest.mark.parametrize("busy", [pytest.param(0, id="zero"), pytest.param(100, id="fully_busy")])
def test_should_sample_device_wide_counters_at_low_rate_when_gpu_observations_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: int
) -> None:
    # Given: one synthetic engine-busy percentage boundary, without optional memory-busy.
    device = tmp_path / "class/drm/card0/device"
    device.mkdir(parents=True)
    (device / "gpu_busy_percent").write_text(str(busy))
    (device / "driver").mkdir()
    sampler, clock = synthetic_sampler(monkeypatch, tmp_path)
    # When: polling twice below the declared interval, then once at its boundary.
    sampler.poll()
    clock[0] = 999_999_999
    sampler.poll()
    clock[0] = 1_000_000_000
    sampler.poll()
    clock[0] = 2_000_000_000
    sampler.poll()
    result = sampler.finish()
    # Then: each device counter has exactly two observations and no process attribution.
    assert result["gpu_scope"] == "device_wide_not_process_attributed"
    assert result["sampler_counter_read_cpu_ns"] == _EXPECTED_POLL_CPU_NS
    assert result["gpu_counters"] == [
        {
            "counter": "card0/gpu_busy_percent",
            "device_driver_identity": f"{device}|{device / 'driver'}",
            "status": "observed",
            "percent_sum": busy * 2,
            "sample_count": 2,
        },
    ]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param("missing", id="missing"),
        pytest.param("permission", id="permission"),
        pytest.param("invalid", id="invalid"),
        pytest.param("negative", id="negative"),
        pytest.param("oversize", id="oversize"),
        pytest.param("vanished", id="vanished"),
        pytest.param("recovered", id="recovered"),
    ],
)
def test_should_mark_device_counter_unassessable_when_reads_fail_or_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    # Given: one synthetic device whose engine-busy counter cannot be trusted.
    device = tmp_path / "class/drm/card0/device"
    device.mkdir(parents=True)
    value = {"invalid": "x", "negative": "-1", "oversize": "101", "recovered": "x"}.get(bad, "50")
    counter = device / "gpu_busy_percent"
    if bad != "missing":
        counter.write_text(value)
    (device / "driver").mkdir()
    sampler, clock = synthetic_sampler(monkeypatch, tmp_path)
    if bad == "permission":
        reader = supervision.counter_text

        def refused(path: Path) -> str:
            if path == counter:
                raise PermissionError("synthetic permission failure")
            return reader(path)

        monkeypatch.setattr(supervision, "counter_text", refused)
    # When: the low-rate observation encounters the error or a disappearing device.
    clock[0] = 1_000_000_000
    sampler.poll()
    if bad == "vanished":
        counter.unlink()
        (device / "driver").rmdir()
        device.rmdir()
        device.parent.rmdir()
        clock[0] = 2_000_000_000
        sampler.poll()
    elif bad == "recovered":
        counter.write_text("0")
        clock[0] = 2_000_000_000
        sampler.poll()
        clock[0] = 3_000_000_000
        sampler.poll()
    result = sampler.finish()
    # Then: no failure is laundered into a zero-utilization device observation.
    assert result["gpu_status"] == "unassessable"
    counters = result["gpu_counters"]
    assert isinstance(counters, list)
    assert counters[0] == {
        "counter": "card0/gpu_busy_percent",
        "device_driver_identity": f"{device}|{device / 'driver'}",
        "status": "unassessable",
        "percent_sum": None,
        "sample_count": 0,
    }


@pytest.mark.parametrize(
    "size", [pytest.param(65_536, id="at_bound"), pytest.param(65_537, id="over_bound")]
)
def test_should_bound_counter_bytes_when_synthetic_read_reaches_limit(
    tmp_path: Path, size: int
) -> None:
    # Given: a fake counter at or immediately beyond the declared byte bound.
    path = tmp_path / "counter"
    path.write_text("1" * size)
    # When: the bounded counter reader consumes it.
    if size == _COUNTER_BYTE_BOUND:
        observed = len(supervision.counter_text(path))
    else:
        with pytest.raises(ValueError):
            supervision.counter_text(path)
        observed = None
    # Then: the exact boundary passes and one extra byte refuses.
    assert observed == (size if size == _COUNTER_BYTE_BOUND else None)


@pytest.mark.parametrize(
    "count", [pytest.param(32, id="at_bound"), pytest.param(33, id="over_bound")]
)
def test_should_bound_device_scan_when_card_inventory_reaches_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    # Given: fake devices only, each with a stable driver and a valid zero busy counter.
    for index in range(count):
        device = tmp_path / f"class/drm/card{index}/device"
        (device / "driver").mkdir(parents=True)
        (device / "gpu_busy_percent").write_text("0")
    sampler, clock = synthetic_sampler(monkeypatch, tmp_path)
    # When: two interval-separated reads encounter the declared inventory bound.
    for now in (1_000_000_000, 2_000_000_000):
        clock[0] = now
        sampler.poll()
    result = sampler.finish()
    # Then: a supported scan reports observed zeros; an oversized scan is unassessable.
    assert result["gpu_status"] == ("observed" if count == _DEVICE_BOUND else "unassessable")
    counters = result["gpu_counters"]
    assert isinstance(counters, list) and len(counters) == (count if count == _DEVICE_BOUND else 0)


def test_should_bound_counter_history_when_cards_change_between_polls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: three synthetic scans, each within 32 devices but exceeding the 64-identity history.
    sampler, clock = synthetic_sampler(monkeypatch, tmp_path)
    monkeypatch.setattr(time, "process_time_ns", lambda: 0)
    cards: list[Path] = []
    for index in range(65):
        device = tmp_path / f"class/drm/card{index}/device"
        (device / "driver").mkdir(parents=True)
        (device / "gpu_busy_percent").write_text("0")
        cards.append(device.parent)
    original = Path.iterdir
    current: list[Path] = []
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda path: iter(current) if path == tmp_path / "class/drm" else original(path),
    )
    # When: present cards rotate without retaining an unbounded historical inventory.
    for position, group in enumerate((cards[:32], cards[32:64], cards[64:]), 1):
        current = group
        clock[0] = position * 1_000_000_000
        sampler.poll()
    result = sampler.finish()
    # Then: the 65th identity refuses admission, rather than resetting vanished failures.
    counters = result["gpu_counters"]
    assert isinstance(counters, list) and len(counters) == _COUNTER_HISTORY_BOUND
    assert result["gpu_status"] == "unassessable"


def test_should_avoid_counter_reads_when_observer_is_explicitly_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a qualification-only off control; any actual counter access is a test failure.
    def forbidden(*_args: object) -> None:
        pytest.fail("disabled observer read a live counter")

    monkeypatch.setattr(supervision, "effective_cpu_capacity", forbidden)
    monkeypatch.setattr(supervision, "_children_cpu_ns", forbidden)
    monkeypatch.setattr(supervision, "counter_text", forbidden)
    device = tmp_path / "class/drm/card0/device"
    (device / "driver").mkdir(parents=True)
    (device / "gpu_busy_percent").write_text("0")
    clock = [0]
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock[0])
    sampler = supervision.UtilizationSampler(sys_root=tmp_path, enabled=False)
    # When: the same producer is polled and finalized with observation explicitly off.
    clock[0] = 2_000_000_000
    sampler.poll()
    result = sampler.finish()
    # Then: absence is machine-readable, not a false observed zero or numerical verdict.
    assert result["observer_mode"] == "disabled_qualification_control"
    assert result["cpu_status"] == result["gpu_status"] == "unassessable"
    assert result["cpu_basis_points"] is None and result["gpu_counters"] == []


@pytest.mark.parametrize("count", [pytest.param(1, id="one_point"), pytest.param(2, id="interval")])
def test_should_require_two_samples_when_producer_publishes_each_gpu_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    # Given: one stable synthetic engine-busy counter and exactly one or two good observations.
    device = tmp_path / "class/drm/card0/device"
    (device / "driver").mkdir(parents=True)
    (device / "gpu_busy_percent").write_text("0")
    sampler, clock = synthetic_sampler(monkeypatch, tmp_path)
    # When: the actual producer finalizes that window, without replay/schema masking its fields.
    for position in range(1, count + 1):
        clock[0] = position * 1_000_000_000
        sampler.poll()
    result = sampler.finish()
    # Then: status, sum, count, window and overall status all retain the same interval minimum.
    observed = count == _MINIMUM_GPU_SAMPLES
    assert result["gpu_status"] == ("observed" if observed else "unassessable")
    assert result["gpu_window_status"] == (
        "interval_samples" if observed else "insufficient_or_unavailable_samples"
    )
    assert result["gpu_counters"] == [
        {
            "counter": "card0/gpu_busy_percent",
            "device_driver_identity": f"{device}|{device / 'driver'}",
            "status": "observed" if observed else "unassessable",
            "percent_sum": 0 if observed else None,
            "sample_count": count if observed else 0,
        }
    ]


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("vanished", id="vanished_after_two"),
        pytest.param("negative", id="negative_after_two"),
        pytest.param("oversize", id="oversize_after_two"),
        pytest.param("binding", id="driver_binding_after_two"),
        pytest.param("resolve", id="missing_driver_after_two"),
        pytest.param("scan", id="scan_failure_after_two"),
    ],
)
def test_should_invalidate_good_window_when_later_device_observation_is_untrustworthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: two genuine synthetic samples, so the interval-minimum guard cannot mask this fault.
    device = tmp_path / "class/drm/card0/device"
    (device / "driver").mkdir(parents=True)
    counter = device / "gpu_busy_percent"
    counter.write_text("0")
    sampler, clock = synthetic_sampler(monkeypatch, tmp_path)
    monkeypatch.setattr(supervision, "_children_cpu_ns", lambda: 100)
    for now in (1_000_000_000, 2_000_000_000):
        clock[0] = now
        sampler.poll()
    assert sampler.finish()["gpu_status"] == "observed"
    if fault == "vanished":
        device.parent.rename(device.parent.with_name("removed"))
    elif fault in {"negative", "oversize"}:
        counter.write_text("-1" if fault == "negative" else "101")
    elif fault == "binding":
        (device / "driver").rename(device / "old-driver")
        (device / "driver").symlink_to(device / "old-driver", target_is_directory=True)
    elif fault == "resolve":
        (device / "driver").rmdir()
    else:
        (tmp_path / "class/drm").rename(tmp_path / "class/removed")
    # When: a third supported poll observes the race, out-of-domain value or scan failure.
    clock[0] = 3_000_000_000
    sampler.poll()
    result = sampler.finish()
    # Then: existing good data is not laundered into a complete observed window after the fault.
    assert result["gpu_status"] == "unassessable"
    counters = result["gpu_counters"]
    assert isinstance(counters, list) and isinstance(counters[0], dict)
    if fault == "scan":
        assert counters[0]["status"] == "observed"
        assert counters[0]["sample_count"] == _MINIMUM_GPU_SAMPLES
    else:
        assert counters[0]["status"] == "unassessable"
        assert counters[0]["percent_sum"] is None and counters[0]["sample_count"] == 0
