"""Best-effort GPU clock and package power telemetry (degrades gracefully)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import cast

from ..jsonio import (
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from ..statistics import decimal_text, median_decimal
from .power_policy import observe_sensor

_DPM_SCLK_ACTIVE = re.compile(r"^\s*\d+\s*:\s*(\d+)\s*[Mm][Hh][Zz]\s*\*\s*$")
_MICROWATTS_PER_WATT = Decimal(1_000_000)


def parse_amdgpu_dpm_sclk_mhz(text: str) -> int | None:
    """Extract the active (*) SCLK in MHz from amdgpu pp_dpm_sclk text, or None."""
    for line in text.splitlines():
        match = _DPM_SCLK_ACTIVE.match(line)
        if match is not None:
            return int(match.group(1))
    return None


def _drm_device_paths(sys_root: Path, gpu_device_path: Path | None) -> list[Path]:
    if gpu_device_path is not None:
        return [gpu_device_path]
    drm_root = sys_root / "class/drm"
    if not drm_root.is_dir():
        return []
    return sorted(drm_root.glob("card[0-9]*/device"))


def observe_gpu_clock(
    sys_root: Path = Path("/sys"),
    *,
    gpu_device_path: Path | None = None,
) -> JsonObject:
    """Observe active GPU SCLK in MHz; degrade gracefully when unavailable."""
    for device in _drm_device_paths(sys_root, gpu_device_path):
        sclk_path = device / "pp_dpm_sclk"
        reading = observe_sensor(sclk_path, numeric=False)
        if reading["status"] == "observed" and isinstance(reading["value"], str):
            mhz = parse_amdgpu_dpm_sclk_mhz(reading["value"])
            if mhz is not None:
                return {
                    "status": "observed",
                    "mhz": mhz,
                    "units": "MHz",
                    "source": str(sclk_path),
                    "reason": None,
                }
            return {
                "status": "unavailable",
                "mhz": None,
                "units": "MHz",
                "source": str(sclk_path),
                "reason": "active_sclk_not_found",
            }
    return {
        "status": "unavailable",
        "mhz": None,
        "units": "MHz",
        "source": None,
        "reason": "gpu_clock_sensor_unavailable",
    }


def _read_hwmon_power(hwmon_dir: Path) -> JsonObject | None:
    label_obs = observe_sensor(hwmon_dir / "power1_label", numeric=False, allow_absent=True)
    label = label_obs["value"] if isinstance(label_obs["value"], str) else None
    for filename in ("power1_average", "power1_input"):
        sensor_path = hwmon_dir / filename
        reading = observe_sensor(sensor_path, numeric=True, allow_absent=True)
        if reading["status"] == "observed" and isinstance(reading["value"], int):
            microwatts = reading["value"]
            return {
                "status": "observed",
                "watts": decimal_text(Decimal(microwatts) / _MICROWATTS_PER_WATT),
                "microwatts": microwatts,
                "units": "W",
                "coverage": "processor_package_cpu_and_gpu",
                "label": label,
                "source": str(sensor_path),
                "reason": None,
            }
    return None


def observe_package_power(
    sys_root: Path = Path("/sys"),
    *,
    gpu_device_path: Path | None = None,
) -> JsonObject:
    """Observe APU/GPU package power draw in watts from hwmon; degrade gracefully."""
    for device in _drm_device_paths(sys_root, gpu_device_path):
        hwmon_root = device / "hwmon"
        if not hwmon_root.is_dir():
            continue
        for hwmon_dir in sorted(hwmon_root.glob("hwmon*")):
            observed = _read_hwmon_power(hwmon_dir)
            if observed is not None:
                return observed
    return {
        "status": "unavailable",
        "watts": None,
        "microwatts": None,
        "units": "W",
        "coverage": "processor_package_cpu_and_gpu",
        "label": None,
        "source": None,
        "reason": "power_sensor_unavailable",
    }


def observe_interval_telemetry(
    sys_root: Path = Path("/sys"),
    *,
    gpu_device_path: Path | None = None,
    include_gpu: bool = True,
) -> JsonObject:
    """Capture GPU clock and package power; never raises on absent sensors."""
    gpu_clock: JsonObject = (
        observe_gpu_clock(sys_root, gpu_device_path=gpu_device_path)
        if include_gpu
        else {
            "status": "not_applicable",
            "mhz": None,
            "units": "MHz",
            "source": None,
            "reason": "cpu_only_route",
        }
    )
    package_power = observe_package_power(
        sys_root, gpu_device_path=gpu_device_path if include_gpu else None
    )
    return {
        "gpu_clock": gpu_clock,
        "package_power": package_power,
    }


def _collect_sensor_telemetry(
    sensor: JsonObject,
    clocks_mhz: list[int],
    clock_sources: list[str],
    powers_w: list[Decimal],
    power_sources: list[str],
) -> None:
    source = str(sensor.get("source", ""))
    values = sensor.get("values")
    if not isinstance(values, list):
        return
    if source.endswith("pp_dpm_sclk"):
        for raw in values:
            if isinstance(raw, str):
                mhz = parse_amdgpu_dpm_sclk_mhz(raw)
                if mhz is not None:
                    clocks_mhz.append(mhz)
                    if source not in clock_sources:
                        clock_sources.append(source)
    elif source.endswith(("power1_average", "power1_input")):
        before = len(powers_w)
        powers_w.extend(
            Decimal(raw) / _MICROWATTS_PER_WATT
            for raw in values
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0
        )
        if len(powers_w) > before and source not in power_sources:
            power_sources.append(source)


def summarize_environment_telemetry(
    environment_records: Sequence[JsonObject | None],
) -> JsonObject:
    """Extract GPU clock (MHz) and package power (W) distributions from environment_diagnostics."""
    clocks_mhz: list[int] = []
    clock_sources: list[str] = []
    powers_w: list[Decimal] = []
    power_sources: list[str] = []
    for record in environment_records:
        sensors = None if record is None else record.get("sensors")
        if not isinstance(sensors, list):
            continue
        for item in require_array(cast(JsonValue, sensors), "sensors"):
            _collect_sensor_telemetry(
                require_object(item, "sensor"),
                clocks_mhz,
                clock_sources,
                powers_w,
                power_sources,
            )
    clock_summary: JsonObject = (
        {
            "status": "observed",
            "units": "MHz",
            "sources": cast(list[JsonValue], clock_sources),
            "sample_count": len(clocks_mhz),
            "minimum_mhz": min(clocks_mhz),
            "median_mhz": decimal_text(median_decimal([Decimal(sample) for sample in clocks_mhz])),
            "maximum_mhz": max(clocks_mhz),
        }
        if clocks_mhz
        else {
            "status": "unavailable",
            "units": "MHz",
            "sources": [],
            "sample_count": 0,
            "reason": "no_gpu_clock_samples",
        }
    )
    power_summary: JsonObject = (
        {
            "status": "observed",
            "units": "W",
            "coverage": "processor_package_cpu_and_gpu",
            "sources": cast(list[JsonValue], power_sources),
            "sample_count": len(powers_w),
            "minimum_watts": decimal_text(min(powers_w)),
            "median_watts": decimal_text(median_decimal(powers_w)),
            "maximum_watts": decimal_text(max(powers_w)),
        }
        if powers_w
        else {
            "status": "unavailable",
            "units": "W",
            "coverage": "processor_package_cpu_and_gpu",
            "sources": [],
            "sample_count": 0,
            "reason": "no_power_samples",
        }
    )
    return {
        "gpu_clock": clock_summary,
        "package_power": power_summary,
    }


__all__ = [
    "observe_gpu_clock",
    "observe_interval_telemetry",
    "observe_package_power",
    "parse_amdgpu_dpm_sclk_mhz",
    "summarize_environment_telemetry",
]
