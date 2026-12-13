"""Read-only host sensor, BLAS, PCI, and hardware-catalog discovery for campaign probes."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from ..jsonio import BenchmarkError
from .hardware_device_specs import TheoreticalDevice, load_theoretical_device

_CPU_TEMPERATURE_SENSORS: tuple[str, ...] = ("k10temp", "coretemp", "zenpower", "acpitz")
DEFAULT_BLAS_LIBRARY_PATHS: tuple[Path, ...] = (
    Path("/usr/lib64/libopenblaso.so.0"),
    Path("/usr/lib64/libopenblas.so.0"),
    Path("/usr/lib/x86_64-linux-gnu/libopenblas.so.0"),
    Path("/usr/lib/libopenblas.so.0"),
)
_PCI_ID_HEX_PATTERN = re.compile(r"^(?:0x)?([0-9a-fA-F]{4})$")
_UEVENT_PCI_ID_PATTERN = re.compile(r"^([0-9a-fA-F]{4}):([0-9a-fA-F]{4})$")
_CPU_RANGE_PATTERN = re.compile(r"^(\d+)(?:-(\d+))?$")


def _read_sysfs_text(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="ascii", errors="strict").strip()
    except OSError, UnicodeDecodeError:
        return None
    return text or None


def discover_cpu_temperature_sensor(sys_root: Path = Path("/sys")) -> Path | None:
    """Discover a preferred Linux hwmon CPU temperature sensor, or return None if absent."""
    hwmon_root = sys_root / "class/hwmon"
    if not hwmon_root.is_dir():
        return None
    by_name: dict[str, Path] = {}
    for monitor in sorted(hwmon_root.glob("hwmon*")):
        sensor_name = _read_sysfs_text(monitor / "name")
        temp_input = monitor / "temp1_input"
        if sensor_name is None or sensor_name in by_name or not temp_input.is_file():
            continue
        by_name[sensor_name] = temp_input
    for preferred in _CPU_TEMPERATURE_SENSORS:
        if preferred in by_name:
            return by_name[preferred]
    return None


def discover_online_cpus(sys_root: Path = Path("/sys")) -> tuple[str, int] | None:
    """Parse /sys/devices/system/cpu/online into (cpu_list_text, thread_count), or None."""
    text = _read_sysfs_text(sys_root / "devices/system/cpu/online")
    if text is None:
        return None
    total_threads = 0
    for segment in text.split(","):
        matched = _CPU_RANGE_PATTERN.fullmatch(segment.strip())
        if matched is None:
            return None
        first_cpu = int(matched.group(1))
        last_cpu = int(matched.group(2)) if matched.group(2) is not None else first_cpu
        if last_cpu < first_cpu:
            return None
        total_threads += last_cpu - first_cpu + 1
    if total_threads < 1:
        return None
    return text, total_threads


def _resolve_gpu_device_dir(sys_root: Path, gpu_device_path: Path | None) -> Path | None:
    if gpu_device_path is not None:
        return gpu_device_path if gpu_device_path.is_dir() else None
    drm_root = sys_root / "class/drm"
    if not drm_root.is_dir():
        return None
    candidates = [entry for entry in sorted(drm_root.glob("card[0-9]*/device")) if entry.is_dir()]
    for candidate in candidates:
        if (candidate / "uevent").is_file() or (candidate / "vendor").is_file():
            return candidate
    return candidates[0] if candidates else None


def _parse_uevent(device_dir: Path) -> dict[str, str]:
    text = _read_sysfs_text(device_dir / "uevent")
    if text is None:
        return {}
    fields: dict[str, str] = {}
    for raw_line in text.splitlines():
        key, sep, value = raw_line.partition("=")
        if sep and key.strip() and value.strip():
            fields[key.strip()] = value.strip()
    return fields


def discover_gpu_pci_bus_id(
    sys_root: Path = Path("/sys"),
    *,
    gpu_device_path: Path | None = None,
) -> str | None:
    """Read PCI_SLOT_NAME from the selected DRM GPU device uevent, or return None."""
    device_dir = _resolve_gpu_device_dir(sys_root, gpu_device_path)
    if device_dir is None:
        return None
    return _parse_uevent(device_dir).get("PCI_SLOT_NAME")


def _normalize_pci_hex(raw: str | None) -> str | None:
    if raw is None:
        return None
    matched = _PCI_ID_HEX_PATTERN.fullmatch(raw.strip())
    if matched is None:
        return None
    return f"0x{matched.group(1).lower()}"


def discover_gpu_pci_ids(
    sys_root: Path = Path("/sys"),
    *,
    gpu_device_path: Path | None = None,
) -> tuple[str, str] | None:
    """Read normalized lowercase (vendor_hex, device_hex) from sysfs vendor/device or uevent."""
    device_dir = _resolve_gpu_device_dir(sys_root, gpu_device_path)
    if device_dir is None:
        return None
    vendor = _normalize_pci_hex(_read_sysfs_text(device_dir / "vendor"))
    device = _normalize_pci_hex(_read_sysfs_text(device_dir / "device"))
    if vendor is not None and device is not None:
        return vendor, device
    raw_pci_id = _parse_uevent(device_dir).get("PCI_ID")
    if raw_pci_id is None:
        return None
    matched = _UEVENT_PCI_ID_PATTERN.fullmatch(raw_pci_id)
    if matched is None:
        return None
    return f"0x{matched.group(1).lower()}", f"0x{matched.group(2).lower()}"


def discover_blas_library(
    *,
    explicit_path: Path | None = None,
    search_paths: Sequence[Path] = DEFAULT_BLAS_LIBRARY_PATHS,
) -> Path | None:
    """Locate an existing OpenBLAS shared library without fabricating a missing path."""
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None
    for candidate in search_paths:
        if candidate.is_file():
            return candidate
    return None


def discover_hardware_device_spec(
    root: Path,
    *,
    explicit_path: Path | None = None,
    gpu_pci_ids: tuple[str, str] | None = None,
) -> tuple[Path, TheoreticalDevice] | None:
    """Validate an explicit hardware device spec or match one unambiguous catalog entry by PCI."""
    if explicit_path is not None:
        resolved = explicit_path if explicit_path.is_absolute() else (root / explicit_path)
        device = load_theoretical_device(root, resolved)
        return resolved.resolve(strict=True), device
    if gpu_pci_ids is None:
        return None
    devices_dir = root / "benchmarks/hardware/devices"
    if not devices_dir.is_dir():
        return None
    target_ids = (gpu_pci_ids[0].casefold(), gpu_pci_ids[1].casefold())
    matches: list[tuple[Path, TheoreticalDevice]] = []
    for candidate in sorted(devices_dir.glob("*.json")):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            loaded = load_theoretical_device(root, candidate)
        except BenchmarkError:
            continue
        if loaded.pci_ids == target_ids:
            matches.append((candidate.resolve(strict=True), loaded))
    if len(matches) != 1:
        return None
    return matches[0]


__all__ = [
    "DEFAULT_BLAS_LIBRARY_PATHS",
    "discover_blas_library",
    "discover_cpu_temperature_sensor",
    "discover_gpu_pci_bus_id",
    "discover_gpu_pci_ids",
    "discover_hardware_device_spec",
    "discover_online_cpus",
]
