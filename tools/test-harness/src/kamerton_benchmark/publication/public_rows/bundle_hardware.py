"""Fail-closed hardware and context identity binding for bundle machine-reference inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ...hardware_limits.context import power_policy_sha256
from ...hardware_limits.errors import ConfigurationError, UnassessablePowerPolicyError
from ...jsonio import JsonObject
from ...machine.gpu_target import GPU_TARGET_BASIS, decode_gfx_target_version

if TYPE_CHECKING:
    from ...hardware_limits.task_limits import DeviceLimits
    from ...hardware_limits.theoretical_limits import TheoreticalDevice


@dataclass(frozen=True, slots=True)
class BundleHardwareIdentity:
    """Observed hardware and power-context identity extracted from a verified bundle."""

    cpu_model_names: tuple[str, ...]
    gpu_pci_bus_id: str | None
    gpu_pci_ids: tuple[str, str] | None
    gpu_architecture: str | None
    power_profile: str | None
    power_policy_sha256: str | None
    power_policy_error: str | None = None
    gpu_pci_error: str | None = None
    gpu_architecture_error: str | None = None


def _observed_sensor_text(container: object, key: str) -> str | None:
    if not isinstance(container, dict):
        return None
    entry = container.get(key)
    if not isinstance(entry, dict) or entry.get("status") != "observed":
        return None
    value = entry.get("value")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _select_bundle_machine(raw: JsonObject, report: JsonObject) -> tuple[object, str | None]:
    start = raw.get("session_start")
    raw_machine = start.get("machine") if isinstance(start, dict) else None
    report_machine = report.get("machine")
    if isinstance(raw_machine, dict) and isinstance(report_machine, dict):
        if raw_machine.get("gpu") != report_machine.get("gpu"):
            return (
                report_machine,
                "measured bundle GPU hardware identity differs between raw and report",
            )
        return report_machine, None
    return (report_machine if isinstance(report_machine, dict) else raw_machine), None


def _extract_bundle_gpu(
    raw: JsonObject, machine: object, machine_error: str | None
) -> tuple[str | None, tuple[str, str] | None, str | None]:
    bus_id: str | None = None
    pci_ids: tuple[str, str] | None = None
    gpu_error = machine_error
    gpu = machine.get("gpu") if isinstance(machine, dict) else None
    if isinstance(gpu, dict):
        device_path = gpu.get("device_path")
        if isinstance(device_path, str) and device_path.strip():
            bus_id = Path(device_path.strip()).name.casefold()
        files = gpu.get("identity_files")
        vendor = _observed_sensor_text(files, "vendor")
        device = _observed_sensor_text(files, "device")
        if vendor is not None and device is not None:
            pci_ids = (vendor.casefold(), device.casefold())
    start = raw.get("session_start")
    start_gpu = start.get("gpu") if isinstance(start, dict) else None
    if isinstance(start_gpu, dict) and start_gpu.get("applicable") is True:
        resolved = start_gpu.get("resolved_device_identity")
        if isinstance(resolved, str) and resolved.strip():
            resolved_bus = Path(resolved.strip()).name.casefold()
            if bus_id is None:
                bus_id = resolved_bus
            elif resolved_bus != bus_id and gpu_error is None:
                gpu_error = (
                    "measured bundle GPU PCI bus identity differs between session_start and machine"
                )
    return bus_id, pci_ids, gpu_error


def _validate_observed_gpu_target(
    target: Mapping[str, object], bus_id: str | None
) -> tuple[str | None, str | None]:
    value = target.get("value")
    version = target.get("gfx_target_version")
    decoded = decode_gfx_target_version(version) if type(version) is int else None
    if (
        not isinstance(value, str)
        or not value.strip()
        or decoded is None
        or value.strip().casefold() != decoded
    ):
        return None, "measured bundle observed GPU target identity is malformed"
    target_pci = target.get("pci_bus_id")
    if bus_id is None or not isinstance(target_pci, str) or not target_pci.strip():
        return None, "measured bundle observed GPU target identity lacks matching PCI location"
    if target_pci.strip().casefold() != bus_id:
        return (
            None,
            "measured bundle observed GPU target PCI location differs from measured GPU device",
        )
    return decoded, None


def _extract_observed_gpu_architecture(
    machine: object, bus_id: str | None, gpu_pci_error: str | None
) -> tuple[str | None, str | None]:
    if gpu_pci_error is not None:
        return None, gpu_pci_error
    gpu = machine.get("gpu") if isinstance(machine, dict) else None
    target = gpu.get("architecture_target") if isinstance(gpu, dict) else None
    if not isinstance(gpu, dict):
        return None, "measured bundle lacks observed GPU hardware identity"
    if target is None:
        return None, "measured bundle lacks observed GPU target identity"
    if not isinstance(target, dict) or target.get("basis") != GPU_TARGET_BASIS:
        return None, "measured bundle observed GPU target identity is malformed"
    status = target.get("status")
    if status == "observed":
        return _validate_observed_gpu_target(target, bus_id)
    reason = target.get("reason")
    detail = f": {reason.strip()}" if isinstance(reason, str) and reason.strip() else ""
    error = (
        f"measured bundle GPU target identity is unassessable{detail}"
        if status == "unassessable"
        else "measured bundle observed GPU target identity is malformed"
    )
    return None, error


def _extract_power_profile(raw: JsonObject) -> str | None:
    start = raw.get("session_start")
    host = start.get("host") if isinstance(start, dict) else None
    host_observed = _observed_sensor_text(host, "power_profile")
    raw_policy = start.get("power_policy") if isinstance(start, dict) else None
    policy_observed = _observed_sensor_text(raw_policy, "power_profile")
    if (
        host_observed is not None
        and policy_observed is not None
        and host_observed != policy_observed
    ):
        return None
    return host_observed if host_observed is not None else policy_observed


def _extract_power_policy_sha256(raw: JsonObject) -> tuple[str | None, str | None]:
    start = raw.get("session_start")
    if not isinstance(start, dict) or "power_policy" not in start or start["power_policy"] is None:
        return None, "measured bundle lacks observed power policy"
    raw_policy = start["power_policy"]
    if not isinstance(raw_policy, dict):
        return None, "measured bundle power_policy is malformed"
    try:
        return power_policy_sha256(raw_policy), None
    except KeyError, TypeError:
        return None, "measured bundle power_policy is malformed"
    except UnassessablePowerPolicyError:
        return None, "measured bundle power_policy is unassessable"
    except ConfigurationError:
        return None, "measured bundle power_policy is malformed"


def bundle_hardware_identity(raw: JsonObject, report: JsonObject) -> BundleHardwareIdentity:
    """Read observed machine, GPU PCI/target, power profile, and policy digest from a bundle."""
    machine, machine_error = _select_bundle_machine(raw, report)
    raw_cpus = machine.get("cpu_model_names") if isinstance(machine, dict) else None
    cpu_names = (
        tuple(item.strip() for item in raw_cpus if isinstance(item, str) and item.strip())
        if isinstance(raw_cpus, list)
        else ()
    )
    bus_id, pci_ids, gpu_pci_error = _extract_bundle_gpu(raw, machine, machine_error)
    gpu_arch, gpu_arch_error = _extract_observed_gpu_architecture(machine, bus_id, gpu_pci_error)
    policy_digest, policy_error = _extract_power_policy_sha256(raw)
    return BundleHardwareIdentity(
        cpu_model_names=cpu_names,
        gpu_pci_bus_id=bus_id,
        gpu_pci_ids=pci_ids,
        gpu_architecture=gpu_arch,
        power_profile=_extract_power_profile(raw),
        power_policy_sha256=policy_digest,
        power_policy_error=policy_error,
        gpu_pci_error=gpu_pci_error,
        gpu_architecture_error=gpu_arch_error,
    )


def _gpu_architecture_base(architecture: str | None) -> str | None:
    if architecture is None:
        return None
    base = architecture.strip().split(":", 1)[0].strip().casefold()
    return base or None


def _bind_gpu_probe(
    selected: DeviceLimits, bundle_hw: BundleHardwareIdentity
) -> tuple[Mapping[str, DeviceLimits] | None, str | None]:
    rung = selected.rungs[0]
    probe_arch = _gpu_architecture_base(rung.gpu_architecture)
    error: str | None = bundle_hw.gpu_pci_error
    if error is None and (bundle_hw.gpu_pci_bus_id is None or rung.gpu_pci_bus_id is None):
        error = "measured bundle or probe lacks GPU PCI hardware identity"
    elif error is None and rung.gpu_pci_bus_id != bundle_hw.gpu_pci_bus_id:
        error = "probe GPU PCI bus identity differs from measured bundle"
    elif error is None and bundle_hw.gpu_architecture is None:
        error = (
            bundle_hw.gpu_architecture_error
            or "measured bundle lacks observed GPU architecture identity"
        )
    elif error is None and probe_arch is None:
        error = "probe lacks GPU architecture identity"
    elif error is None and probe_arch != bundle_hw.gpu_architecture:
        error = "probe GPU architecture differs from measured bundle"
    return (None, error) if error is not None else ({"GPU": selected}, None)


def _bind_cpu_probe(
    selected: DeviceLimits, bundle_hw: BundleHardwareIdentity
) -> tuple[Mapping[str, DeviceLimits] | None, str | None]:
    rung = selected.rungs[0]
    if not bundle_hw.cpu_model_names or rung.cpu_model_name is None:
        return None, "measured bundle or probe lacks CPU hardware identity"
    if rung.cpu_model_name not in bundle_hw.cpu_model_names:
        return None, "probe CPU model identity differs from measured bundle"
    return {"CPU": selected}, None


def _probe_context_error(selected: DeviceLimits, bundle_hw: BundleHardwareIdentity) -> str | None:
    rung = selected.rungs[0]
    if bundle_hw.power_profile is None or not rung.power_profile:
        return "measured bundle or probe lacks observed power profile"
    if rung.power_profile != bundle_hw.power_profile:
        return "probe power profile differs from measured bundle"
    if bundle_hw.power_policy_sha256 is None:
        return bundle_hw.power_policy_error or "measured bundle lacks observed power policy"
    if rung.power_policy_sha256 != bundle_hw.power_policy_sha256:
        return "probe observed power policy or boot identity differs from measured bundle"
    return None


def bind_probe_limits(
    limits: Mapping[str, DeviceLimits] | None,
    target_device: Literal["CPU", "GPU"],
    bundle_hw: BundleHardwareIdentity,
) -> tuple[Mapping[str, DeviceLimits] | None, str | None]:
    """Bind verified probe limits to the bundle's observed hardware and power context."""
    selected = None if limits is None else limits.get(target_device)
    if selected is None:
        return None, None
    context_error = _probe_context_error(selected, bundle_hw)
    if context_error is not None:
        return None, context_error
    if target_device == "GPU":
        return _bind_gpu_probe(selected, bundle_hw)
    return _bind_cpu_probe(selected, bundle_hw)


def _cpu_model_tokens(text: str, *, separator: str) -> tuple[str, ...]:
    return tuple(text.casefold().split(separator, 1)[0].split())


def _cpu_model_matches(device: TheoreticalDevice, bundle_hw: BundleHardwareIdentity) -> str | None:
    if not bundle_hw.cpu_model_names:
        return "measured bundle lacks observed CPU hardware identity"
    expected_tokens = _cpu_model_tokens(device.name, separator=" (")
    if not expected_tokens or not any(
        _cpu_model_tokens(name, separator=" w/ ") == expected_tokens
        for name in bundle_hw.cpu_model_names
    ):
        return "hardware specification CPU identity differs from measured bundle"
    return None


def _bind_cpu_device_spec(
    device: TheoreticalDevice, bundle_hw: BundleHardwareIdentity
) -> tuple[TheoreticalDevice | None, str | None]:
    cpu_error = _cpu_model_matches(device, bundle_hw)
    if cpu_error is not None:
        return None, cpu_error
    if (
        device.kind == "apu"
        and device.pci_ids is not None
        and bundle_hw.gpu_pci_ids is not None
        and bundle_hw.gpu_pci_ids != device.pci_ids
    ):
        return None, "hardware specification APU PCI identity differs from measured bundle"
    return device, None


def _gpu_identity_error(device: TheoreticalDevice, bundle_hw: BundleHardwareIdentity) -> str | None:
    if bundle_hw.gpu_pci_error is not None:
        return bundle_hw.gpu_pci_error
    if bundle_hw.gpu_architecture is None:
        return (
            bundle_hw.gpu_architecture_error
            or "measured bundle lacks observed GPU target identity for hardware specification"
        )
    if device.pci_ids is not None:
        if bundle_hw.gpu_pci_ids is None:
            return "measured bundle lacks observed GPU PCI vendor/device identity"
        if bundle_hw.gpu_pci_ids != device.pci_ids:
            return "hardware specification GPU PCI identity differs from measured bundle"
    if device.architecture_target is not None:
        expected_arch = device.architecture_target.casefold()
        if bundle_hw.gpu_architecture != expected_arch:
            return "hardware specification GPU target differs from measured bundle"
    return None


def _bind_gpu_device_spec(
    device: TheoreticalDevice, bundle_hw: BundleHardwareIdentity
) -> tuple[TheoreticalDevice | None, str | None]:
    if device.pci_ids is None and device.architecture_target is None:
        return None, "hardware specification lacks verifiable GPU hardware identity"
    if device.kind == "apu":
        cpu_error = _cpu_model_matches(device, bundle_hw)
        if cpu_error is not None:
            return None, cpu_error
    gpu_error = _gpu_identity_error(device, bundle_hw)
    if gpu_error is not None:
        return None, gpu_error
    return device, None


def bind_device_spec(
    device: TheoreticalDevice | None,
    target_device: Literal["CPU", "GPU"],
    bundle_hw: BundleHardwareIdentity,
) -> tuple[TheoreticalDevice | None, str | None]:
    """Bind a hardware-device/v1 specification to the bundle's observed hardware identity."""
    if device is None:
        return None, None
    if (target_device == "CPU" and device.kind == "gpu") or (
        target_device == "GPU" and device.kind == "cpu"
    ):
        return None, "hardware specification device kind differs from measured bundle"
    if target_device == "GPU":
        return _bind_gpu_device_spec(device, bundle_hw)
    return _bind_cpu_device_spec(device, bundle_hw)


__all__ = [
    "BundleHardwareIdentity",
    "bind_device_spec",
    "bind_probe_limits",
    "bundle_hardware_identity",
]
