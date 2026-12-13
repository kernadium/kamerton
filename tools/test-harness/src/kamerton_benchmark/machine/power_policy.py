"""Shared sysfs/procfs sensor and stable power-policy observation helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast
from uuid import UUID

from ..jsonio import JsonObject, JsonValue, require_object

_SENSOR_TEXT_LIMIT: Final = 65536  # Bounded sysfs input, not a selected fitness value.
_MAINS_TYPES: Final = frozenset({"Mains", "USB", "USB_PD"})
_MAX_POWER_SUPPLIES: Final = 128
_PCI_BUS_ID_CHARS: Final = frozenset("0123456789abcdefABCDEF:.")
CPU_POLICY_FIELDS: Final = (
    "scaling_governor",
    "energy_performance_preference",
    "scaling_min_freq",
    "scaling_max_freq",
)
GPU_POLICY_FIELDS: Final = ("power_dpm_force_performance_level", "pp_power_profile_mode")


def _path_is_absent(path: Path) -> bool:
    """Return True only when path is genuinely missing inside an accessible directory."""
    if not path.parent.is_dir():
        return False
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def observe_sensor(path: Path, *, numeric: bool = True, allow_absent: bool = False) -> JsonObject:
    """Read one bounded ASCII sysfs or procfs sensor without fabricating healthy defaults."""
    try:
        with path.open(encoding="ascii") as stream:
            text = stream.read(_SENSOR_TEXT_LIMIT + 1)
        if len(text) > _SENSOR_TEXT_LIMIT:
            raise ValueError("sensor read bound")
        value = int(text.strip()) if numeric else text.strip()
        if value == "" or (isinstance(value, int) and value < 0):
            raise ValueError("negative sensor")
        return {"status": "observed", "value": value, "source": str(path)}
    except FileNotFoundError:
        if allow_absent and _path_is_absent(path):
            return {"status": "absent", "value": None, "source": str(path)}
        return {"status": "unassessable", "value": None, "source": str(path)}
    except OSError, UnicodeError, ValueError:
        return {"status": "unassessable", "value": None, "source": str(path)}


def _classify_power_supplies(
    entries: list[Path],
) -> tuple[list[JsonObject], bool, bool]:
    """Classify mains readings, system batteries, and unreadable power_supply entries."""
    readings: list[JsonObject] = []
    has_system_battery = False
    unreadable_entry = False
    for supply in entries:
        supply_type = observe_sensor(supply / "type", numeric=False)
        if supply_type["status"] != "observed":
            unreadable_entry = True
            continue
        kind = supply_type["value"]
        if kind in _MAINS_TYPES:
            readings.append(observe_sensor(supply / "online"))
        elif kind == "Battery":
            scope = observe_sensor(supply / "scope", numeric=False, allow_absent=True)
            if scope["status"] == "unassessable":
                unreadable_entry = True
            elif scope["status"] == "absent" or scope["value"] != "Device":
                has_system_battery = True
    return readings, has_system_battery, unreadable_entry


def observe_mains(sys_root: Path) -> JsonObject:
    """Observe AC/USB mains status; readable desktop sysfs with no system battery is online."""
    power_supply_dir = sys_root / "class/power_supply"
    try:
        if not power_supply_dir.is_dir():
            return {"status": "unassessable", "supplies": []}
        entries = sorted(power_supply_dir.iterdir())
    except OSError:
        return {"status": "unassessable", "supplies": []}
    if len(entries) > _MAX_POWER_SUPPLIES:
        return {"status": "unassessable", "supplies": []}
    readings, has_system_battery, unreadable_entry = _classify_power_supplies(entries)
    values = [row["value"] for row in readings]
    status = (
        "online"
        if any(value in (1, 2) for value in values)
        else "unassessable"
        if unreadable_entry or any(value not in (0, 1, 2) for value in values)
        else "offline"
        if readings
        else "unassessable"
        if has_system_battery
        else "online"
    )
    return {"status": status, "supplies": cast(list[JsonValue], readings)}


def observe_boot_id_sha256(proc_root: Path) -> tuple[str | None, str | None]:
    """Read and hash Linux kernel boot_id; return (digest, None) or (None, reason)."""
    boot = observe_sensor(proc_root / "sys/kernel/random/boot_id", numeric=False)
    if boot["status"] != "observed" or not isinstance(boot["value"], str):
        return None, "unassessable"
    try:
        boot_id = str(UUID(boot["value"]))
    except ValueError:
        return None, "malformed"
    return hashlib.sha256(boot_id.encode("ascii")).hexdigest(), None


def observe_cpu_policy_sensors(sys_root: Path) -> list[JsonValue]:
    """Read stable CPU frequency-scaling policy files across every cpufreq policy."""
    return [
        observe_sensor(path / name, numeric=False)
        for path in sorted((sys_root / "devices/system/cpu/cpufreq").glob("policy*"))
        for name in CPU_POLICY_FIELDS
    ]


def _observe_gpu_hwmon_power_caps(device: Path) -> list[JsonValue]:
    hwmon_root = device / "hwmon"
    try:
        entries = sorted(hwmon_root.iterdir())
    except FileNotFoundError:
        if _path_is_absent(hwmon_root):
            return []
        return [{"status": "unassessable", "value": None, "source": str(hwmon_root)}]
    except OSError:
        return [{"status": "unassessable", "value": None, "source": str(hwmon_root)}]
    return [
        observe_sensor(entry / "power1_cap", allow_absent=True)
        for entry in entries
        if entry.name.startswith("hwmon") and (entry.is_dir() or entry.is_symlink())
    ]


def observe_gpu_policy_sensors(sys_root: Path, gpu_pci_bus_id: str) -> list[JsonValue]:
    """Read stable GPU DPM/power-cap policy files for the bound physical PCI device."""
    if not gpu_pci_bus_id or any(char not in _PCI_BUS_ID_CHARS for char in gpu_pci_bus_id):
        raise ValueError("GPU power identity needs the actual bound PCI bus ID")
    device = (sys_root / "bus/pci/devices" / gpu_pci_bus_id).resolve(strict=True)
    if not device.is_relative_to(sys_root.resolve()):
        raise ValueError("GPU power-policy path escapes sysfs")
    gpu: list[JsonValue] = [
        observe_sensor(device / name, numeric=False, allow_absent=True)
        for name in GPU_POLICY_FIELDS
    ]
    gpu.extend(_observe_gpu_hwmon_power_caps(device))
    return gpu


def observe_stable_power_policy(
    sys_root: Path,
    environment: Mapping[str, JsonValue],
    *,
    gpu_pci_bus_id: str | None = None,
    proc_root: Path = Path("/proc"),
    strict: bool = True,
) -> JsonObject:
    """Observe the exact stable power-policy and boot-identity fields shared by probes and runs."""
    power_profile = require_object(environment["power_profile"], "power profile")
    mains = require_object(environment["mains"], "mains")
    boot_sha, boot_error = observe_boot_id_sha256(proc_root)
    if boot_sha is None and strict:
        raise ValueError(f"actual machine boot identity is {boot_error}")
    cpu_policies = observe_cpu_policy_sensors(sys_root)
    gpu_policies: list[JsonValue] = []
    if gpu_pci_bus_id is not None:
        if strict:
            gpu_policies = observe_gpu_policy_sensors(sys_root, gpu_pci_bus_id)
        else:
            try:
                gpu_policies = observe_gpu_policy_sensors(sys_root, gpu_pci_bus_id)
            except OSError, ValueError:
                gpu_policies = []
    return {
        "power_profile": power_profile,
        "mains": mains,
        "cpu_policies": cpu_policies,
        "gpu_policies": gpu_policies,
        "gpu_pci_bus_id": gpu_pci_bus_id,
        "host_boot_id_sha256": boot_sha,
    }


def observe_session_power_policy(
    sys_root: Path,
    *,
    gpu_device_path: str | None,
    proc_root: Path = Path("/proc"),
) -> JsonObject:
    """Observe session-start stable power policy from the bound sysfs/procfs roots."""
    environment: JsonObject = {
        "power_profile": observe_sensor(
            sys_root / "class/platform-profile/platform-profile-0/profile", numeric=False
        ),
        "mains": observe_mains(sys_root),
    }
    gpu_pci_bus_id = Path(gpu_device_path).resolve().name if gpu_device_path is not None else None
    return observe_stable_power_policy(
        sys_root,
        environment,
        gpu_pci_bus_id=gpu_pci_bus_id,
        proc_root=proc_root,
        strict=False,
    )


__all__ = [
    "CPU_POLICY_FIELDS",
    "GPU_POLICY_FIELDS",
    "observe_boot_id_sha256",
    "observe_cpu_policy_sensors",
    "observe_gpu_policy_sensors",
    "observe_mains",
    "observe_sensor",
    "observe_session_power_policy",
    "observe_stable_power_policy",
]
