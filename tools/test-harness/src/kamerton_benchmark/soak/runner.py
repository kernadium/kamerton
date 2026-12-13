"""Soak session execution loop, pass/fail gate evaluation, and SVG curve rendering."""

from __future__ import annotations

import collections
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict

from ..jsonio import BenchmarkError, JsonObject
from ..machine.exclusive_gpu import EXCLUSIVE_GPU_ERROR_CODE, require_exclusive_gpu_access
from .sensors import (
    GPU_MEMORY_METHOD,
    HOST_MEMORY_METHOD,
    UNAVAILABLE,
    SoakMemorySampler,
    sample_soak_sensors,
)
from .spec import (
    DEFAULT_SOAK_PATHS,
    DEFAULT_SOAK_SETTINGS,
    SoakObservation,
    SoakPaths,
    SoakRouteSpec,
    SoakSessionDriver,
    SoakSettings,
)

SOAK_REPORT_SCHEMA = "kamerton.soak-report/v1"
_NS_PER_S = 1_000_000_000
_SLOWDOWN_WINDOW = 5
_MIN_TREND_SAMPLES = 45
_WHOLE_SOAK_SERIES = 28
_WHOLE_SOAK_ALPHA = 0.01
_PER_SERIES_ALPHA = _WHOLE_SOAK_ALPHA / _WHOLE_SOAK_SERIES
_MK_CRITICAL_Z = statistics.NormalDist().inv_cdf(1.0 - _PER_SERIES_ALPHA)
_TREND_ASSUMPTIONS_AND_LIMITS = (
    "One-sided tie-corrected Mann-Kendall normal approximation over complete measured samples "
    "with continuity correction for positive S at per-series alpha = 0.01/28 (nominal <= 1% "
    "whole-soak union bound across 28 series without assuming independence across routes). "
    "All-tied complete series report no trend. The 1% rate is nominal under independent temporal "
    "noise, not a guarantee under positively autocorrelated allocator noise; a significant upward "
    "trend across the measured window (such as an early ramp or level shift to a plateau) is not "
    "proof of a continuing leak, while the independent peak cap remains enforced."
)
_SVG_SKIP = frozenset(("minute", "phase", "step_count"))
_PROPAGATE_BENCHMARK_CODES = frozenset({"BENCH_DESCENDANT_CLEANUP", EXCLUSIVE_GPU_ERROR_CODE})


def _mann_kendall_stats(values: list[int]) -> tuple[int, float, float]:
    sample_count = len(values)
    score = 0
    for idx in range(sample_count - 1):
        left = values[idx]
        for right in values[idx + 1 :]:
            if right > left:
                score += 1
            elif right < left:
                score -= 1
    tie_term = sum(
        count * (count - 1) * (2 * count + 5)
        for count in collections.Counter(values).values()
        if count > 1
    )
    variance = (sample_count * (sample_count - 1) * (2 * sample_count + 5) - tie_term) / 18.0
    if variance <= 0.0 or score == 0:
        return score, variance, 0.0
    if score > 0:
        return score, variance, (score - 1) / math.sqrt(variance)
    return score, variance, (score + 1) / math.sqrt(variance)


def _memory_trend(samples: list[JsonObject], device: str, expected: int) -> JsonObject:
    """Run one-sided tie-corrected Mann-Kendall without a bytes/minute policy threshold."""
    values: list[int] = []
    for sample in samples:
        current = sample.get("memory_current_bytes")
        value = current.get(device) if isinstance(current, dict) else None
        if type(value) is int and value > 0:
            values.append(value)
    row: JsonObject = {
        "basis": "sampled_current_bytes",
        "method": "proc_status_vmrss" if device == "host" else GPU_MEMORY_METHOD,
        "test_method": "mann_kendall_one_sided_tie_corrected",
        "expected_samples": expected,
        "observed_samples": len(samples),
        "valid_samples": len(values),
        "minimum_scheduled_samples": _MIN_TREND_SAMPLES,
        "alpha_per_series": _PER_SERIES_ALPHA,
        "whole_soak_series_count": _WHOLE_SOAK_SERIES,
        "nominal_whole_soak_alpha_union_bound": _WHOLE_SOAK_ALPHA,
        "critical_z": _MK_CRITICAL_Z,
        "assumptions_and_limits": _TREND_ASSUMPTIONS_AND_LIMITS,
        "status": "unavailable",
    }
    if expected < _MIN_TREND_SAMPLES:
        return {**row, "reason": "too_few_scheduled_samples"}
    if len(samples) != expected or len(values) != len(samples):
        return {**row, "reason": "incomplete_current_series"}

    score, variance, z_score = _mann_kendall_stats(values)
    row["kendall_s"] = score
    row["variance_s"] = variance
    row["z_score"] = z_score
    if z_score > _MK_CRITICAL_Z:
        return {**row, "status": "upward_trend"}
    return {**row, "status": "no_trend_detected"}


def _check_memory(
    route: SoakRouteSpec, settings: SoakSettings, obs: SoakObservation, fails: list[str]
) -> JsonObject:
    warm_p, meas_p = obs.warmup_peaks, obs.measured_peaks
    samples = [row for row in obs.minute_samples if row.get("phase") == "measured"]
    current_devices = {
        device
        for sample in obs.minute_samples
        if isinstance(current := sample.get("memory_current_bytes"), dict)
        for device in current
    }
    devices = sorted(set(warm_p) | set(meas_p) | current_devices | {"host"})
    expected = -(-settings.measured_seconds // settings.minute_interval_seconds)
    if route.device == "GPU" and not any(dev != "host" for dev in devices):
        fails.append("missing_required_memory:gpu")
    cadence_ms = round(settings.gpu_poll_interval_ns / 1_000_000, 3)
    out: JsonObject = {}
    for dev in devices:
        warm, meas, host = warm_p.get(dev), meas_p.get(dev), dev == "host"
        row: JsonObject = {
            "basis": "kernel_high_water_mark" if host else "sampled_maximum",
            "method": HOST_MEMORY_METHOD if host else GPU_MEMORY_METHOD,
            "cadence_ms": None if host else cadence_ms,
            "warmup_peak_bytes": warm if warm is not None else UNAVAILABLE,
            "measured_peak_bytes": meas if meas is not None else UNAVAILABLE,
        }
        if warm is None or meas is None or warm <= 0 or meas <= 0:
            fails.append(f"missing_required_memory:{dev}")
            row["status"] = "failed"
        else:
            allowed = warm + max(
                int(warm * settings.memory_growth_ratio_max), settings.memory_growth_floor_bytes
            )
            row.update(
                {
                    "allowed_peak_bytes": allowed,
                    "growth_bytes": meas - warm,
                    "status": "failed" if meas > allowed else "passed",
                }
            )
            if meas > allowed:
                fails.append(f"memory_growth:{dev}:{meas}>{allowed}")
        trend = _memory_trend(samples, dev, expected)
        row["trend"] = trend
        if trend["status"] != "no_trend_detected":
            row["status"] = "failed"
            if trend["status"] == "upward_trend":
                fails.append(f"memory_upward_trend:{dev}")
            else:
                fails.append(f"memory_trend_unavailable:{dev}:{trend['reason']}")
        out[dev] = row
    return out


def _check_loss_speed(
    settings: SoakSettings, obs: SoakObservation, fails: list[str], flags: list[str]
) -> tuple[JsonObject, JsonObject]:
    wl, el = obs.warmup_loss, obs.end_loss
    if wl is None or el is None or not (math.isfinite(wl) and math.isfinite(el)):
        fails.append("non_finite_or_missing_loss")
        loss_blk: JsonObject = {
            "warmup_loss": wl if wl is not None and math.isfinite(wl) else UNAVAILABLE,
            "end_loss": el if el is not None and math.isfinite(el) else UNAVAILABLE,
            "status": "failed",
        }
    else:
        exploded = (wl <= 0.0 < el) or (wl > 0.0 and el > settings.loss_explosion_ratio_max * wl)
        if exploded:
            fails.append(f"loss_explosion:{el}>{settings.loss_explosion_ratio_max}*{wl}")
        if el > wl:
            flags.append("loss_increased")
        loss_blk = {
            "warmup_loss": wl,
            "end_loss": el,
            "ratio": None if wl == 0.0 else round(el / wl, 6),
            "status": "failed" if exploded else "passed",
        }
    meds = [
        int(str(row["step_time_median_ns"]))
        for row in obs.minute_samples
        if row.get("phase") == "measured" and isinstance(row.get("step_time_median_ns"), int)
    ]
    win = min(_SLOWDOWN_WINDOW, len(meds) // 2)
    speed_blk: JsonObject = {"window_minutes": win, "slowdown_ratio": None, "flagged": False}
    if win >= 1:
        first_m, last_m = statistics.median(meds[:win]), statistics.median(meds[-win:])
        ratio_s = (last_m - first_m) / first_m if first_m > 0 else 0.0
        flagged = ratio_s > settings.slowdown_flag_ratio_max
        if flagged:
            flags.append(f"slowdown_above_threshold:{ratio_s:.4f}")
        speed_blk = {
            "window_minutes": win,
            "first_window_median_ns": round(first_m, 3),
            "last_window_median_ns": round(last_m, 3),
            "slowdown_ratio": round(ratio_s, 6),
            "flagged": flagged,
        }
    return loss_blk, speed_blk


def evaluate_soak(route: SoakRouteSpec, settings: SoakSettings, obs: SoakObservation) -> JsonObject:
    """Apply hard soak pass/fail gates (crash, memory, loss) and non-failing flags."""
    fails: list[str] = [f"crash:{obs.crash_reason}"] if obs.crash_reason is not None else []
    flags: list[str] = []
    mem_cmp = _check_memory(route, settings, obs, fails)
    loss_blk, speed_blk = _check_loss_speed(settings, obs, fails, flags)
    changed = settings.changed_settings()
    return {
        "schema": SOAK_REPORT_SCHEMA,
        "route": route._asdict(),
        "settings": {**asdict(settings), "memory_growth_floor_unit": "MiB"},
        "changed_settings": changed,
        "release_evidence": not changed,
        "status": "failed" if fails else "passed",
        "hard_failures": list(fails),
        "flags": list(flags),
        "step_counts": {"warmup": obs.warmup_steps, "measured": obs.measured_steps},
        "vmhwm_reset_supported": obs.vmhwm_reset_supported,
        "memory_comparison": mem_cmp,
        "loss_check": loss_blk,
        "speed_check": speed_blk,
        "minute_samples": list(obs.minute_samples),
    }


def run_soak_session(
    route: SoakRouteSpec,
    driver: SoakSessionDriver,
    settings: SoakSettings = DEFAULT_SOAK_SETTINGS,
    *,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    paths: SoakPaths = DEFAULT_SOAK_PATHS,
) -> JsonObject:
    """Execute one live warm-up + measured soak session alone on the GPU and evaluate it."""
    require_exclusive_gpu_access("standalone training soak session")
    sampler = SoakMemorySampler(driver.pids, paths.proc_root, settings.gpu_poll_interval_ns)
    samples: list[JsonObject] = []

    def _run_phase(phase: str, seconds: int) -> int:
        start = clock_ns()
        end, steps, total = start + seconds * _NS_PER_S, [], 0
        interval = settings.minute_interval_seconds * _NS_PER_S
        next_sample = start + interval
        while True:
            steps.append(driver.run_step())
            total += 1
            sampler.poll_once()
            now = clock_ns()
            if now >= next_sample or now >= end:
                obs = sample_soak_sensors(driver.pids(), paths.proc_root, paths.sys_root)
                samples.append(
                    {
                        "minute": len(samples) + 1,
                        "phase": phase,
                        "step_count": len(steps),
                        "step_time_median_ns": int(statistics.median(steps)),
                        "step_time_worst_ns": max(steps),
                        "memory_peak_bytes": sampler.snapshot(phase),
                        **obs,
                    }
                )
                # Keep deadlines anchored to phase start. A long step spanning more
                # than one deadline produces one real reading, never synthetic backfill.
                steps = []
                next_sample = start + ((now - start) // interval + 1) * interval
            if now >= end:
                return total

    wl = el = crash = None
    warm_steps = meas_steps = 0
    sampler.start()
    try:
        warm_steps = _run_phase("warmup", settings.warmup_seconds)
        sampler.switch_to_measured()
        meas_steps = _run_phase("measured", settings.measured_seconds)
        driver.finish()
    except Exception as caught:
        if isinstance(caught, BenchmarkError) and caught.code in _PROPAGATE_BENCHMARK_CODES:
            raise
        crash = f"{type(caught).__name__}: {caught}"
    finally:
        warm_peaks, meas_peaks = sampler.stop()
    if crash is None:
        try:
            wl = driver.replay_warmup_loss(warm_steps)
            el = driver.measure_end_loss()
        except Exception as caught:
            if isinstance(caught, BenchmarkError) and caught.code in _PROPAGATE_BENCHMARK_CODES:
                raise
            crash = f"{type(caught).__name__}: {caught}"
    return evaluate_soak(
        route,
        settings,
        SoakObservation(
            warmup_peaks=warm_peaks,
            measured_peaks=meas_peaks,
            warmup_loss=wl,
            end_loss=el,
            minute_samples=samples,
            crash_reason=crash,
            vmhwm_reset_supported=sampler.vmhwm_reset_supported,
            warmup_steps=warm_steps,
            measured_steps=meas_steps,
        ),
    )


def render_soak_curves_svg(report: JsonObject) -> str:
    """Render all minute-by-minute soak telemetry (incl. per-device memory) as a standalone SVG."""
    raw = report.get("minute_samples")
    rows = [row for row in raw if isinstance(row, dict)] if isinstance(raw, list) else []
    series: dict[str, list[float]] = {}
    for row in rows:
        for key, item in row.items():
            if key in _SVG_SKIP:
                continue
            entries = (
                [(f"{key}:{dev}", val) for dev, val in sorted(item.items())]
                if isinstance(item, dict)
                else [(key, item)]
            )
            for label, val in entries:
                bucket = series.setdefault(label, [])
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    bucket.append(float(val))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{20 + len(series) * 74}">'
    ]
    for idx, (title, vals) in enumerate(series.items()):
        y_top = 12 + idx * 74
        parts.append(f'<text x="12" y="{y_top + 14}" font-size="12">{title}</text>')
        if vals:
            lo, hi = min(vals), max(vals)
            span, denom = (hi - lo if hi > lo else 1.0), max(len(vals) - 1, 1)
            pts = " ".join(
                f"{12 + 616 * pos / denom:.1f},{y_top + 20 + 40 * (1 - (val - lo) / span):.1f}"
                for pos, val in enumerate(vals)
            )
            parts.append(
                f'<polyline fill="none" stroke="#1f77b4" stroke-width="1.5" points="{pts}"/>'
            )
        else:
            parts.append(f'<text x="24" y="{y_top + 40}" font-size="11">{UNAVAILABLE}</text>')
    return "\n".join([*parts, "</svg>"])
