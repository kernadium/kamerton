"""Top-level fail-closed validator for ``benchmarks/hardware/``."""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from jsonschema import Draft202012Validator

from .device_checks import DeviceCheckPolicy, check_device_semantics
from .errors import HardwareConfigError, HardwareConfigFinding, HardwareConfigReport
from .hygiene import hygiene_findings
from .loading import build_schema_validators, load_strict_object, schema_findings

DEFAULT_STALE_DAYS = 180
_HARDWARE_DIR = Path("benchmarks/hardware")
_SCHEMAS_DIR = Path("benchmarks/schemas")


def _err(code: str, relative_path: str, message: str) -> HardwareConfigFinding:
    return HardwareConfigFinding("error", code, relative_path, message)


def _check_one_data_type(
    entry: Mapping[str, object],
    index: int,
    seen_ids: set[str],
    seen_names: set[str],
    relative_path: str,
) -> list[HardwareConfigFinding]:
    findings: list[HardwareConfigFinding] = []
    type_id = str(entry["id"])
    ptr = f"types[{index}] ({type_id})"
    if type_id in seen_ids:
        findings.append(_err("HW_DUPLICATE_TYPE_ID", relative_path, f"{ptr}: duplicate id"))
    seen_ids.add(type_id)
    lowered_id = type_id.lower()
    if lowered_id in seen_names:
        findings.append(_err("HW_ALIAS_COLLISION", relative_path, f"{ptr}: id collides with alias"))
    seen_names.add(lowered_id)
    for alias in cast(list[str], entry["aliases"]):
        key = alias.lower()
        if key in seen_names:
            findings.append(
                _err(
                    "HW_ALIAS_COLLISION",
                    relative_path,
                    f"{ptr}: alias '{alias}' collides with another id or alias",
                )
            )
        seen_names.add(key)
    findings.extend(_check_data_type_layout(entry, ptr, relative_path))
    return findings


def _check_data_type_layout(
    entry: Mapping[str, object], ptr: str, relative_path: str
) -> list[HardwareConfigFinding]:
    findings: list[HardwareConfigFinding] = []
    family = entry["family"]
    float_layout = entry["float_layout"]
    role = entry["storage_role"]
    packing = entry["stored_packing"]
    if family == "float" and float_layout is None:
        findings.append(
            _err("HW_FLOAT_LAYOUT_MISSING", relative_path, f"{ptr}: float requires float_layout")
        )
    elif family != "float" and float_layout is not None:
        findings.append(
            _err(
                "HW_FLOAT_LAYOUT_FORBIDDEN",
                relative_path,
                f"{ptr}: non-float must have null float_layout",
            )
        )
    if role == "compute_rounding_grid":
        if packing is not None:
            findings.append(
                _err(
                    "HW_GRID_PACKING_FORBIDDEN",
                    relative_path,
                    f"{ptr}: compute_rounding_grid must have null stored_packing",
                )
            )
        if entry["configurator_selectable"] is True:
            findings.append(
                _err(
                    "HW_GRID_SELECTABLE_FORBIDDEN",
                    relative_path,
                    f"{ptr}: compute_rounding_grid must set configurator_selectable=false",
                )
            )
    elif packing is None:
        findings.append(
            _err("HW_PACKING_MISSING", relative_path, f"{ptr}: stored type requires stored_packing")
        )
    elif isinstance(float_layout, Mapping) and isinstance(packing, Mapping):
        width = (
            1
            + int(cast(int, float_layout["exponent_bits"]))
            + int(cast(int, float_layout["fraction_bits"]))
        )
        if packing["elements_per_block"] == 1 and packing["bits_per_block"] != width:
            bits = packing["bits_per_block"]
            findings.append(
                _err(
                    "HW_FLOAT_WIDTH_MISMATCH",
                    relative_path,
                    f"{ptr}: float_layout width {width} differs from bits_per_block {bits}",
                )
            )
    return findings


def _validate_data_types(
    repository_root: Path, validator: Draft202012Validator
) -> tuple[tuple[str, ...], list[HardwareConfigFinding]]:
    relative_path = str(_HARDWARE_DIR / "data-types.json")
    path = repository_root / relative_path
    try:
        document, findings = load_strict_object(path, relative_path)
    except HardwareConfigError as error:
        return (), [_err(error.code, relative_path, error.message)]
    s_errors = schema_findings(validator, document, relative_path)
    findings.extend(s_errors)
    if s_errors:
        return (), findings
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    type_ids: list[str] = []
    for index, entry in enumerate(cast(list[Mapping[str, object]], document["types"])):
        type_ids.append(str(entry["id"]))
        findings.extend(_check_one_data_type(entry, index, seen_ids, seen_names, relative_path))
    findings.extend(hygiene_findings(document, relative_path))
    return tuple(type_ids), findings


def _validate_devices(
    repository_root: Path,
    validator: Draft202012Validator,
    policy: DeviceCheckPolicy,
) -> tuple[tuple[str, ...], list[HardwareConfigFinding], list[HardwareConfigFinding]]:
    devices_rel = _HARDWARE_DIR / "devices"
    devices_dir = repository_root / devices_rel
    errors: list[HardwareConfigFinding] = []
    warnings: list[HardwareConfigFinding] = []
    if not devices_dir.is_dir() or devices_dir.is_symlink():
        errors.append(
            _err("HW_DEVICES_DIR_MISSING", str(devices_rel), "devices directory missing or symlink")
        )
        return (), errors, warnings
    device_ids: list[str] = []
    for entry in sorted(devices_dir.iterdir(), key=lambda item: item.name):
        rel_path = str(devices_rel / entry.name)
        if entry.is_symlink() or not entry.is_file() or entry.suffix != ".json":
            errors.append(
                _err("HW_UNEXPECTED_DEVICE_ENTRY", rel_path, "devices/ allows regular .json only")
            )
            continue
        try:
            document, load_errors = load_strict_object(entry, rel_path)
        except HardwareConfigError as error:
            errors.append(_err(error.code, rel_path, error.message))
            continue
        errors.extend(load_errors)
        s_errors = schema_findings(validator, document, rel_path)
        errors.extend(s_errors)
        if s_errors:
            continue
        device_errors, device_warnings = check_device_semantics(
            document,
            expected_id=entry.stem,
            relative_path=rel_path,
            policy=policy,
        )
        errors.extend(device_errors)
        warnings.extend(device_warnings)
        device_ids.append(str(document["id"]))
    if not device_ids:
        errors.append(
            _err("HW_NO_DEVICES", str(devices_rel), "devices/ must contain at least one device")
        )
    return tuple(device_ids), errors, warnings


def _validate_catalog(
    repository_root: Path, validator: Draft202012Validator, device_ids: frozenset[str]
) -> list[HardwareConfigFinding]:
    relative_path = str(_HARDWARE_DIR / "catalog.json")
    path = repository_root / relative_path
    try:
        document, findings = load_strict_object(path, relative_path)
    except HardwareConfigError as error:
        return [_err(error.code, relative_path, error.message)]
    s_errors = schema_findings(validator, document, relative_path)
    findings.extend(s_errors)
    if s_errors:
        return findings
    seen_groups: set[str] = set()
    listed_devices: set[str] = set()
    for group in cast(list[Mapping[str, object]], document["groups"]):
        group_id = str(group["id"])
        if group_id in seen_groups:
            findings.append(_err("HW_DUPLICATE_GROUP_ID", relative_path, f"duplicate '{group_id}'"))
        seen_groups.add(group_id)
        for device_id in cast(list[str], group["devices"]):
            if device_id not in device_ids:
                findings.append(
                    _err(
                        "HW_CATALOG_UNKNOWN_DEVICE",
                        relative_path,
                        f"group '{group_id}' references missing device '{device_id}'",
                    )
                )
            elif device_id in listed_devices:
                findings.append(
                    _err(
                        "HW_CATALOG_DUPLICATE_DEVICE",
                        relative_path,
                        f"device '{device_id}' appears in more than one catalog group",
                    )
                )
            listed_devices.add(device_id)
    findings.extend(
        _err(
            "HW_ORPHAN_DEVICE",
            relative_path,
            f"device '{orphan}' exists in devices/ but is missing from catalog.json groups",
        )
        for orphan in sorted(device_ids - listed_devices)
    )
    findings.extend(_check_catalog_compare(document, device_ids, relative_path))
    findings.extend(hygiene_findings(document, relative_path))
    return findings


def _check_catalog_compare(
    document: Mapping[str, object], device_ids: frozenset[str], relative_path: str
) -> list[HardwareConfigFinding]:
    findings: list[HardwareConfigFinding] = []
    limits = cast(Mapping[str, int], document["compare_limits"])
    default_compare = cast(list[str], document["default_compare"])
    low, high = limits["min"], limits["max"]
    if low > high:
        findings.append(
            _err(
                "HW_COMPARE_LIMITS_INVERTED",
                relative_path,
                f"compare_limits.min ({low}) exceeds max ({high})",
            )
        )
    if not (low <= len(default_compare) <= high):
        findings.append(
            _err(
                "HW_DEFAULT_COMPARE_BOUNDS",
                relative_path,
                f"default_compare length {len(default_compare)} outside [{low}, {high}]",
            )
        )
    findings.extend(
        _err(
            "HW_CATALOG_UNKNOWN_DEVICE",
            relative_path,
            f"default_compare references missing device '{device_id}'",
        )
        for device_id in default_compare
        if device_id not in device_ids
    )
    return findings


def validate_hardware_config(
    repository_root: Path,
    *,
    stale_days: int = DEFAULT_STALE_DAYS,
    reference_date: datetime.date | None = None,
) -> HardwareConfigReport:
    """Validate ``benchmarks/hardware/`` fail-closed against Draft 2020-12 schemas and rules."""

    if stale_days < 0:
        raise HardwareConfigError("HW_INVALID_STALE_DAYS", "stale_days must be non-negative")
    effective_date = reference_date or datetime.datetime.now(tz=datetime.UTC).date()
    validators = build_schema_validators(repository_root / _SCHEMAS_DIR)
    type_ids, type_errors = _validate_data_types(
        repository_root, validators["hardware-data-types.schema.json"]
    )
    policy = DeviceCheckPolicy(
        known_types=frozenset(type_ids),
        reference_date=effective_date,
        stale_days=stale_days,
    )
    device_ids, device_errors, warnings = _validate_devices(
        repository_root,
        validators["hardware-device.schema.json"],
        policy,
    )
    catalog_errors = _validate_catalog(
        repository_root, validators["hardware-catalog.schema.json"], frozenset(device_ids)
    )
    return HardwareConfigReport(
        device_ids=device_ids,
        data_type_ids=type_ids,
        errors=(*type_errors, *device_errors, *catalog_errors),
        warnings=tuple(warnings),
    )


__all__ = ["DEFAULT_STALE_DAYS", "validate_hardware_config"]
