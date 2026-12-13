"""Unit tests for soak memory-growth, trend, loss, and slowdown judgment gates."""

from __future__ import annotations

import math
import random
import statistics
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.soak import (
    DEFAULT_MEMORY_GROWTH_FLOOR_BYTES,
    DEFAULT_SOAK_SETTINGS,
    UNAVAILABLE,
    SoakObservation,
    SoakSettings,
    evaluate_soak,
    soak_route_spec,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_GIB = 1024**3
_MIB = 1024**2
_DEFAULT_MEASURED_MINUTES = 45
_WHOLE_SOAK_SERIES = 28
_WHOLE_SOAK_ALPHA = 0.01
_PER_SERIES_ALPHA = _WHOLE_SOAK_ALPHA / _WHOLE_SOAK_SERIES
_EXPECTED_CRITICAL_Z = statistics.NormalDist().inv_cdf(1.0 - _PER_SERIES_ALPHA)
_SIMULATION_SEED = 536
_SIMULATION_TRIALS = 4_000
_MAX_SEEDED_FLAT_FALSE_ALARMS = 8
_AR1_RHO = 0.7
_CORRELATED_NOISE_TRIALS = 400


def _synthetic_minutes(measured_medians_ns: list[int]) -> list[JsonObject]:
    def row(minute: int, phase: str, med_ns: int) -> JsonObject:
        return {
            "minute": minute,
            "phase": phase,
            "step_count": 10,
            "step_time_median_ns": med_ns,
            "step_time_worst_ns": med_ns + 100,
            "memory_current_bytes": {"host": 260 * _MIB},
            "memory_peak_bytes": {"host": 305 * _MIB},
            "open_files": 12,
            "thread_count": 4,
            "gpu_busy_percent": UNAVAILABLE,
            "gpu_temp_c": UNAVAILABLE,
            "gpu_power_w": UNAVAILABLE,
            "cpu_freq_mhz": 3800.0,
            "cpu_temp_c": 54.0,
        }

    return [
        row(1, "warmup", measured_medians_ns[0]),
        *(row(idx, "measured", med_ns) for idx, med_ns in enumerate(measured_medians_ns, start=2)),
    ]


def _str_list(report: JsonObject, key: str) -> list[str]:
    return [str(item) for item in require_array(report[key], key)]


def test_should_fail_closed_when_crash_or_memory_growth_exceeds_limit() -> None:
    # Given: CPU and multi-GPU routes using default settings (release_evidence=True)
    cpu_route = soak_route_spec(_REPO_ROOT, "dotnet_optimized", "cpu_simd")
    gpu_route = soak_route_spec(_REPO_ROOT, "cpp_hip", "rocm_hip")
    minutes = _synthetic_minutes([10_000] * 45)

    # When: evaluating default pass, crash, 100 MiB floor breach, and 2% per-GPU breach
    clean_pass = evaluate_soak(
        cpu_route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation(
            warmup_peaks={"host": _GIB},
            measured_peaks={"host": _GIB + 50 * _MIB},
            warmup_loss=2.0,
            end_loss=1.8,
            minute_samples=minutes,
        ),
    )
    crash_rep = evaluate_soak(
        cpu_route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation(
            warmup_peaks={"host": _GIB},
            measured_peaks={"host": _GIB},
            warmup_loss=2.0,
            end_loss=1.8,
            minute_samples=minutes,
            crash_reason="RuntimeError: segfault",
        ),
    )
    floor_breach = evaluate_soak(
        cpu_route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation(
            warmup_peaks={"host": _GIB},
            measured_peaks={"host": _GIB + DEFAULT_MEMORY_GROWTH_FLOOR_BYTES + 1},
            warmup_loss=2.0,
            end_loss=1.8,
            minute_samples=minutes,
        ),
    )
    ratio_breach = evaluate_soak(
        gpu_route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation(
            warmup_peaks={
                "host": _GIB,
                "gpu:0000:01:00.0": 10 * _GIB,
                "gpu:0000:02:00.0": 10 * _GIB,
            },
            measured_peaks={
                "host": _GIB,
                "gpu:0000:01:00.0": 10 * _GIB + int(0.01 * 10 * _GIB),
                "gpu:0000:02:00.0": 10 * _GIB + int(0.02 * 10 * _GIB) + 1,
            },
            warmup_loss=2.0,
            end_loss=1.8,
            minute_samples=minutes,
        ),
    )

    # Then: clean default pass has release_evidence=True; crash and memory breaches fail closed
    assert clean_pass["status"] == "passed" and clean_pass["release_evidence"] is True
    assert crash_rep["status"] == "failed"
    assert any("crash:RuntimeError" in item for item in _str_list(crash_rep, "hard_failures"))
    assert floor_breach["status"] == "failed"
    assert any("memory_growth:host:" in item for item in _str_list(floor_breach, "hard_failures"))
    assert ratio_breach["status"] == "failed"
    assert any(
        "memory_growth:gpu:0000:02:00.0:" in item
        for item in _str_list(ratio_breach, "hard_failures")
    )


def test_should_fail_closed_when_required_host_or_gpu_memory_reading_is_missing() -> None:
    # Given: CPU and GPU routes missing required host or GPU memory readings
    cpu_route = soak_route_spec(_REPO_ROOT, "dotnet_optimized", "cpu_simd")
    gpu_route = soak_route_spec(_REPO_ROOT, "cpp_hip", "rocm_hip")
    minutes = _synthetic_minutes([10_000] * 45)

    # When: host warmup peak is absent, GPU readings are absent, or GPU measured peak disappears
    missing_host = evaluate_soak(
        cpu_route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation({}, {"host": _GIB}, 2.0, 1.8, minutes),
    )
    missing_gpu = evaluate_soak(
        gpu_route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation({"host": _GIB}, {"host": _GIB}, 2.0, 1.8, minutes),
    )
    missing_measured_gpu = evaluate_soak(
        gpu_route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation(
            {"host": _GIB, "gpu:0000:01:00.0": 2 * _GIB}, {"host": _GIB}, 2.0, 1.8, minutes
        ),
    )

    # Then: every missing required memory reading fails the soak and never passes silently
    assert missing_host["status"] == "failed"
    assert "missing_required_memory:host" in _str_list(missing_host, "hard_failures")
    assert missing_gpu["status"] == "failed"
    assert "missing_required_memory:gpu" in _str_list(missing_gpu, "hard_failures")
    assert missing_measured_gpu["status"] == "failed"
    assert "missing_required_memory:gpu:0000:01:00.0" in _str_list(
        missing_measured_gpu, "hard_failures"
    )


@pytest.mark.parametrize(
    "device",
    (
        pytest.param("host", id="host"),
        pytest.param("gpu:0000:01:00.0", id="gpu"),
    ),
)
@pytest.mark.parametrize(
    ("offsets", "verdict", "reason"),
    (
        pytest.param(list(range(45)), "upward_trend", None, id="linear-rise"),
        pytest.param([index // 5 for index in range(45)], "upward_trend", None, id="stepped-rise"),
        pytest.param(
            [*range(21), *([21] * 24)],
            "upward_trend",
            None,
            id="early-ramp-plateau-window-trend",
        ),
        pytest.param([0] * 22 + [10] * 23, "upward_trend", None, id="mid-level-shift"),
        pytest.param([0] * 45, "no_trend_detected", None, id="all-tied-flat"),
        pytest.param([1, 0, 2] * 15, "no_trend_detected", None, id="bounded-oscillation"),
        pytest.param(list(reversed(range(45))), "no_trend_detected", None, id="falling"),
        pytest.param([0] * 40 + [4, 0, 5, 0, 8], "no_trend_detected", None, id="late-burst"),
        pytest.param(
            [0] * 44 + [None],
            "unavailable",
            "incomplete_current_series",
            id="missing-final-reading",
        ),
        pytest.param(
            [0] * 44,
            "unavailable",
            "incomplete_current_series",
            id="short-series",
        ),
    ),
)
def test_should_judge_required_device_currents_when_inside_fixed_peak_envelope(
    device: str, offsets: list[int | None], verdict: str, reason: str | None
) -> None:
    # Given: a device current-memory series inside a fixed peak envelope
    gpu = device != "host"
    route = soak_route_spec(
        _REPO_ROOT, "cpp_hip" if gpu else "dotnet_optimized", "rocm_hip" if gpu else "cpu_simd"
    )
    peaks = {"host": _GIB, device: _GIB}
    minutes = _synthetic_minutes([10_000] * len(offsets))
    for row, offset in zip(minutes[1:], offsets, strict=True):
        current = require_object(row["memory_current_bytes"], "current")
        if offset is None:
            current.pop(device, None)
        else:
            current[device] = (260 + offset) * _MIB
    # When: evaluating the soak observation with zero peak growth
    report = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(peaks, peaks, 2.0, 1.8, minutes)
    )
    # Then: the trend verdict and hard failures match the observed current-memory series
    comparison = require_object(report["memory_comparison"], "memory comparison")
    device_row = require_object(comparison[device], "device memory")
    trend = require_object(device_row["trend"], "trend")
    assert trend["status"] == verdict and trend.get("reason") == reason
    assert trend["expected_samples"] == _DEFAULT_MEASURED_MINUTES
    assert trend["alpha_per_series"] == _PER_SERIES_ALPHA
    assert trend["critical_z"] == _EXPECTED_CRITICAL_Z
    assert device_row["growth_bytes"] == 0
    if verdict != "unavailable" and offsets == [0] * _DEFAULT_MEASURED_MINUTES:
        assert trend["kendall_s"] == 0 and trend["variance_s"] == 0.0 and trend["z_score"] == 0.0
    failures = _str_list(report, "hard_failures")
    match verdict:
        case "upward_trend":
            assert failures == [f"memory_upward_trend:{device}"]
        case "unavailable":
            assert set(failures) == {
                f"memory_trend_unavailable:{dev}:{reason}"
                for dev in (peaks if len(offsets) < _DEFAULT_MEASURED_MINUTES else [device])
            }
        case _:
            assert failures == []
    assert report["status"] == ("passed" if verdict == "no_trend_detected" else "failed")


@pytest.mark.parametrize(
    "measured_minutes",
    (
        pytest.param(3, id="three-minutes"),
        pytest.param(24, id="twenty-four-minutes"),
    ),
)
def test_should_report_short_rehearsal_as_unjudgeable_when_memory_is_flat(
    measured_minutes: int,
) -> None:
    # Given: a shortened rehearsal with fewer than the 45 calibrated measured samples
    route = soak_route_spec(_REPO_ROOT, "dotnet_optimized", "cpu_simd")
    settings = SoakSettings(measured_seconds=measured_minutes * 60)
    peaks = {"host": _GIB}
    minutes = _synthetic_minutes([100] * measured_minutes)
    # When: evaluating the short rehearsal with flat memory readings
    report = evaluate_soak(route, settings, SoakObservation(peaks, peaks, 2.0, 1.8, minutes))
    # Then: the report fails closed without extrapolating the 45-sample calibration
    assert report["status"] == "failed" and report["release_evidence"] is False
    assert report["hard_failures"] == ["memory_trend_unavailable:host:too_few_scheduled_samples"]


def _evaluate_host_series(bytes_series: list[int]) -> JsonObject:
    route = soak_route_spec(_REPO_ROOT, "dotnet_optimized", "cpu_simd")
    minutes = _synthetic_minutes([10_000] * len(bytes_series))
    for row, reading in zip(minutes[1:], bytes_series, strict=True):
        require_object(row["memory_current_bytes"], "current")["host"] = reading
    peaks = {"host": 2 * _GIB}
    return evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(peaks, peaks, 2.0, 1.8, minutes)
    )


def _trend_object(report: JsonObject) -> JsonObject:
    comparison = require_object(report["memory_comparison"], "memory comparison")
    device_row = require_object(comparison["host"], "host memory")
    return require_object(device_row["trend"], "trend")


def _count_upward_flags(
    trials: int, base: int, noise_span: int, slope_per_min: int, rng: random.Random
) -> tuple[int, JsonObject]:
    flags = 0
    first_report: JsonObject = {}
    for trial in range(trials):
        series = [
            base + minute * slope_per_min + rng.randint(-noise_span, noise_span)
            for minute in range(_DEFAULT_MEASURED_MINUTES)
        ]
        report = _evaluate_host_series(series)
        if trial == 0:
            first_report = report
        flags += int(_trend_object(report)["status"] == "upward_trend")
    return flags, first_report


def test_should_separate_flat_seeded_noise_from_steady_growth_when_running_controls() -> None:
    # Given: seeded IID flat noise and +1 MiB/min growth at +/-1, +/-4, and +/-16 MiB noise
    base = 2048 * _MIB
    flat_counts: list[int] = []
    slope_counts: list[int] = []
    first_flat_report: JsonObject = {}

    # When: running 4,000 seeded trials at each noise level for flat and +1 MiB/min controls
    for span_mib in (1, 4, 16):
        flat_flags, first_report = _count_upward_flags(
            _SIMULATION_TRIALS, base, span_mib * _MIB, 0, random.Random(_SIMULATION_SEED)
        )
        slope_flags, _ = _count_upward_flags(
            _SIMULATION_TRIALS, base, span_mib * _MIB, _MIB, random.Random(_SIMULATION_SEED)
        )
        if not first_flat_report:
            first_flat_report = first_report
        flat_counts.append(flat_flags)
        slope_counts.append(slope_flags)

    # Then: flat noise stays within the nominal rate and +1 MiB/min is caught at every noise scale
    assert first_flat_report["status"] == "passed"
    assert all(count <= _MAX_SEEDED_FLAT_FALSE_ALARMS for count in flat_counts)
    assert slope_counts == [_SIMULATION_TRIALS, _SIMULATION_TRIALS, _SIMULATION_TRIALS]


def test_should_disclose_limits_and_keep_peak_cap_when_noise_is_autocorrelated() -> None:
    # Given: positively autocorrelated AR(1) stationary noise and a flat peak-breaching soak
    rng = random.Random(_SIMULATION_SEED)
    base = 260 * _MIB
    correlated_flags = 0
    last_report: JsonObject = {}
    for _ in range(_CORRELATED_NOISE_TRIALS):
        state = 0.0
        series: list[int] = []
        for _ in range(_DEFAULT_MEASURED_MINUTES):
            state = _AR1_RHO * state + rng.gauss(0.0, 1.0)
            series.append(base + round(state * _MIB))
        last_report = _evaluate_host_series(series)
        correlated_flags += int(_trend_object(last_report)["status"] == "upward_trend")

    route = soak_route_spec(_REPO_ROOT, "dotnet_optimized", "cpu_simd")
    flat_minutes = _synthetic_minutes([10_000] * _DEFAULT_MEASURED_MINUTES)

    # When: evaluating correlated noise and an independent peak-envelope breach with flat readings
    peak_breach = evaluate_soak(
        route,
        DEFAULT_SOAK_SETTINGS,
        SoakObservation(
            {"host": _GIB},
            {"host": _GIB + DEFAULT_MEMORY_GROWTH_FLOOR_BYTES + 1},
            2.0,
            1.8,
            flat_minutes,
        ),
    )

    # Then: autocorrelation and plateau limits are disclosed, and the peak cap still fails closed
    trend = _trend_object(last_report)
    disclosure = str(trend["assumptions_and_limits"])
    assert correlated_flags > 0
    assert "autocorrelated" in disclosure and "not proof of a continuing leak" in disclosure
    assert trend["whole_soak_series_count"] == _WHOLE_SOAK_SERIES
    assert trend["nominal_whole_soak_alpha_union_bound"] == _WHOLE_SOAK_ALPHA
    assert peak_breach["status"] == "failed"
    assert any("memory_growth:host:" in item for item in _str_list(peak_breach, "hard_failures"))


def test_should_enforce_loss_and_slowdown_rules_when_evaluating_soak_outcomes() -> None:
    # Given: synthetic steady, slowed (>5%), and faster (-30%) measured soak windows
    route = soak_route_spec(_REPO_ROOT, "rust_optimized", "cpu_native")
    steady = _synthetic_minutes([10_000] * 45)
    slowed_min = _synthetic_minutes([10_000] * 40 + [10_600] * 5)
    faster_min = _synthetic_minutes([10_000] * 40 + [7_000] * 5)
    host = {"host": _GIB}

    # When: evaluating non-finite, >10x, zero->pos, mild rise, >5% slowdown, and faster runs
    nan_rep = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(host, host, 1.0, math.nan, steady)
    )
    inf_rep = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(host, host, math.inf, 1.0, steady)
    )
    exp_rep = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(host, host, 1.0, 10.01, steady)
    )
    zero_rep = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(host, host, 0.0, 0.5, steady)
    )
    rise_rep = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(host, host, 1.0, 1.2, steady)
    )
    slow_rep = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(host, host, 2.0, 1.5, slowed_min)
    )
    fast_rep = evaluate_soak(
        route, DEFAULT_SOAK_SETTINGS, SoakObservation(host, host, 2.0, 1.5, faster_min)
    )

    # Then: broken loss fails; mild rise and >5% slowdown flag without failing; faster passes
    assert nan_rep["status"] == "failed" and "non_finite_or_missing_loss" in _str_list(
        nan_rep, "hard_failures"
    )
    assert inf_rep["status"] == "failed" and "non_finite_or_missing_loss" in _str_list(
        inf_rep, "hard_failures"
    )
    assert exp_rep["status"] == "failed" and any(
        "loss_explosion:" in item for item in _str_list(exp_rep, "hard_failures")
    )
    assert zero_rep["status"] == "failed" and any(
        "loss_explosion:" in item for item in _str_list(zero_rep, "hard_failures")
    )
    assert rise_rep["status"] == "passed" and "loss_increased" in _str_list(rise_rep, "flags")
    assert slow_rep["status"] == "passed" and any(
        "slowdown_above_threshold:" in item for item in _str_list(slow_rep, "flags")
    )
    assert fast_rep["status"] == "passed" and fast_rep["flags"] == []
