"""Observed GPU architecture target matched uniquely by PCI location in Linux KFD topology."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import JsonObject, JsonValue

GPU_TARGET_BASIS = "kfd_topology_pci_location_match"
_PCI_BUS_ID_RE = re.compile(r"^([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([01][0-9a-fA-F])\.([0-7])\Z")
_KFD_HEX_MAX_NIBBLE = 0xF
_KFD_VERSION_MIN = 10_000
_PROPERTIES_BYTES = 65_536
_KV_FIELDS = 2


@dataclass(frozen=True, slots=True)
class _KfdNodeMatch:
    source: Path
    gfx_target_version: int
    vendor_id: int | None
    device_id: int | None


def parse_pci_bus_id(bus_id: str) -> tuple[str, int, int] | None:
    """Parse canonical PCI BDF text into (lowercased bus_id, domain, Linux pci_dev_id)."""
    match = _PCI_BUS_ID_RE.fullmatch(bus_id.strip())
    if match is None:
        return None
    domain = int(match.group(1), 16)
    bus = int(match.group(2), 16)
    device = int(match.group(3), 16)
    function = int(match.group(4), 16)
    location_id = (bus << 8) | (device << 3) | function
    return bus_id.strip().casefold(), domain, location_id


def decode_gfx_target_version(version: int) -> str | None:
    """Decode Linux KFD gfx_target_version (major*10000 + minor*100 + stepping) to gfx name."""
    if type(version) is not int or version < _KFD_VERSION_MIN:
        return None
    major = version // 10_000
    minor = (version // 100) % 100
    stepping = version % 100
    if (
        major < 1
        or not (0 <= minor <= _KFD_HEX_MAX_NIBBLE)
        or not (0 <= stepping <= _KFD_HEX_MAX_NIBBLE)
    ):
        return None
    return f"gfx{major}{minor:x}{stepping:x}"


def _unassessable(source: Path, pci_bus_id: str | None, reason: str) -> JsonObject:
    return {
        "status": "unassessable",
        "value": None,
        "source": str(source),
        "basis": GPU_TARGET_BASIS,
        "pci_bus_id": pci_bus_id,
        "gfx_target_version": None,
        "reason": reason,
    }


def _read_kfd_properties(props_path: Path) -> dict[str, int] | None:
    try:
        with props_path.open(encoding="ascii") as stream:
            text = stream.read(_PROPERTIES_BYTES)
    except OSError, UnicodeDecodeError:
        return None
    fields: dict[str, int] = {}
    wanted = frozenset(
        {"domain", "location_id", "gfx_target_version", "vendor_id", "device_id", "simd_count"}
    )
    for raw_line in text.splitlines():
        parts = raw_line.split()
        if len(parts) != _KV_FIELDS or parts[0] not in wanted:
            continue
        try:
            fields[parts[0]] = int(parts[1], 10)
        except ValueError:
            return None
    if "domain" not in fields or "location_id" not in fields or "gfx_target_version" not in fields:
        return None
    return fields


def _observed_hex_id(identity_files: Mapping[str, JsonValue] | None, key: str) -> int | None:
    if identity_files is None:
        return None
    entry = identity_files.get(key)
    if not isinstance(entry, dict) or entry.get("status") != "observed":
        return None
    value = entry.get("value")
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return int(value.strip(), 16)
    except ValueError:
        return None


def _scan_kfd_nodes(
    nodes_root: Path, expected_domain: int, expected_location_id: int
) -> tuple[list[_KfdNodeMatch], str | None]:
    try:
        entries = sorted(nodes_root.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return [], "KFD topology nodes directory is unavailable"
    matches: list[_KfdNodeMatch] = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        props_path = entry / "properties"
        fields = _read_kfd_properties(props_path)
        if fields is None:
            return [], "KFD topology node properties could not be read"
        if fields["domain"] != expected_domain or fields["location_id"] != expected_location_id:
            continue
        version = fields["gfx_target_version"]
        if version == 0:
            if fields.get("simd_count", 0) > 0:
                return [], "matching KFD GPU node lacks gfx_target_version"
            continue
        if version < 0:
            return [], "KFD topology gfx_target_version is invalid"
        matches.append(
            _KfdNodeMatch(
                source=props_path,
                gfx_target_version=version,
                vendor_id=fields.get("vendor_id"),
                device_id=fields.get("device_id"),
            )
        )
    return matches, None


def _validate_unique_match(
    match: _KfdNodeMatch,
    bus_id: str,
    identity_files: Mapping[str, JsonValue] | None,
) -> JsonObject:
    target = decode_gfx_target_version(match.gfx_target_version)
    if target is None:
        return _unassessable(match.source, bus_id, "KFD topology gfx_target_version is invalid")
    sysfs_vendor = _observed_hex_id(identity_files, "vendor")
    sysfs_device = _observed_hex_id(identity_files, "device")
    vendor_mismatch = (
        sysfs_vendor is not None and match.vendor_id is not None and sysfs_vendor != match.vendor_id
    )
    device_mismatch = (
        sysfs_device is not None and match.device_id is not None and sysfs_device != match.device_id
    )
    if vendor_mismatch or device_mismatch:
        return _unassessable(
            match.source, bus_id, "KFD topology PCI vendor/device differs from sysfs GPU device"
        )
    return {
        "status": "observed",
        "value": target,
        "source": str(match.source),
        "basis": GPU_TARGET_BASIS,
        "pci_bus_id": bus_id,
        "gfx_target_version": match.gfx_target_version,
        "reason": None,
    }


def observe_gpu_architecture_target(
    device_path: Path,
    *,
    sys_root: Path = Path("/sys"),
    identity_files: Mapping[str, JsonValue] | None = None,
) -> JsonObject:
    """Observe the GPU gfx target uniquely matched to the resolved PCI location in KFD topology."""
    nodes_root = sys_root / "class/kfd/kfd/topology/nodes"
    parsed = parse_pci_bus_id(device_path.resolve().name)
    if parsed is None:
        return _unassessable(nodes_root, None, "resolved GPU device path is not a PCI bus location")
    bus_id, expected_domain, expected_location_id = parsed
    if not nodes_root.is_dir():
        return _unassessable(nodes_root, bus_id, "KFD topology nodes directory is unavailable")
    matches, scan_error = _scan_kfd_nodes(nodes_root, expected_domain, expected_location_id)
    if scan_error is not None:
        return _unassessable(nodes_root, bus_id, scan_error)
    if len(matches) != 1:
        reason = (
            "no KFD topology GPU node matched the resolved PCI location"
            if not matches
            else "ambiguous KFD topology GPU nodes matched the resolved PCI location"
        )
        return _unassessable(nodes_root, bus_id, reason)
    return _validate_unique_match(matches[0], bus_id, identity_files)


__all__ = [
    "GPU_TARGET_BASIS",
    "decode_gfx_target_version",
    "observe_gpu_architecture_target",
    "parse_pci_bus_id",
]
