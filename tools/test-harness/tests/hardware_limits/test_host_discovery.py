"""Unit tests for read-only host sensor, BLAS, PCI, and hardware-catalog discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.hardware_limits.host_discovery import (
    discover_blas_library,
    discover_cpu_temperature_sensor,
    discover_gpu_pci_bus_id,
    discover_gpu_pci_ids,
    discover_hardware_device_spec,
    discover_online_cpus,
)
from kamerton_benchmark.jsonio import BenchmarkError

from hardware_limits.hardware_limits_e2e_support import copy_hardware_config

_STRIX_SPEC_REL = Path("benchmarks/hardware/devices/strix-halo.json")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def test_should_prefer_k10temp_and_fall_back_when_discovering_cpu_temp_sensor(
    tmp_path: Path,
) -> None:
    # Given: hwmon sensors with acpitz, coretemp, and k10temp (plus one sensor lacking temp1_input)
    sys_root = tmp_path / "sys"
    _write_text(sys_root / "class/hwmon/hwmon0/name", "acpitz\n")
    _write_text(sys_root / "class/hwmon/hwmon0/temp1_input", "40000\n")
    _write_text(sys_root / "class/hwmon/hwmon1/name", "coretemp\n")
    _write_text(sys_root / "class/hwmon/hwmon1/temp1_input", "42000\n")
    _write_text(sys_root / "class/hwmon/hwmon2/name", "k10temp\n")
    # Missing temp1_input on hwmon2 should be skipped, falling back to coretemp.
    assert discover_cpu_temperature_sensor(sys_root) == sys_root / "class/hwmon/hwmon1/temp1_input"

    # When: k10temp exposes temp1_input
    _write_text(sys_root / "class/hwmon/hwmon2/temp1_input", "45000\n")

    # Then: k10temp wins over coretemp and acpitz
    assert discover_cpu_temperature_sensor(sys_root) == sys_root / "class/hwmon/hwmon2/temp1_input"


def test_should_return_none_when_cpu_temp_sensor_sysfs_is_absent(tmp_path: Path) -> None:
    # Given: a missing sysfs root directory without hwmon entries.
    # When: discovering the CPU temperature sensor under the absent root.
    # Then: discovery returns None.
    assert discover_cpu_temperature_sensor(tmp_path / "missing-sys") is None


def test_should_parse_ranges_and_reject_malformed_when_discovering_online_cpus(
    tmp_path: Path,
) -> None:
    # Given: a sysfs online CPU file path populated with valid, malformed, and missing states.
    sys_root = tmp_path / "sys"
    online_path = sys_root / "devices/system/cpu/online"

    # When: writing valid ranges, invalid ranges, and unlinking the online CPU file.
    _write_text(online_path, "0-31\n")
    # Then: valid ranges return parsed counts while malformed or absent files return None.
    assert discover_online_cpus(sys_root) == ("0-31", 32)

    _write_text(online_path, "0-3,8,10-11\n")
    assert discover_online_cpus(sys_root) == ("0-3,8,10-11", 7)

    _write_text(online_path, "5-2\n")
    assert discover_online_cpus(sys_root) is None

    _write_text(online_path, "invalid\n")
    assert discover_online_cpus(sys_root) is None

    online_path.unlink()
    assert discover_online_cpus(sys_root) is None


def test_should_discover_gpu_pci_ids_when_reading_sysfs_or_uevent_fallback(tmp_path: Path) -> None:
    # Given: DRM uevent metadata, explicit sysfs vendor/device files, and an empty sysfs root.
    sys_root = tmp_path / "sys"
    drm_dev = sys_root / "class/drm/card1/device"
    _write_text(
        drm_dev / "uevent",
        "DRIVER=amdgpu\nPCI_ID=1002:1586\nPCI_SLOT_NAME=0000:c3:00.0\n",
    )

    # Auto-discovered from DRM card when vendor/device files are absent (uses PCI_ID fallback)
    # When: querying GPU PCI bus ID and PCI IDs from DRM fallback, explicit path, and empty root.
    # Then: fallback and explicit paths return normalized IDs while empty sysfs returns None.
    assert discover_gpu_pci_bus_id(sys_root) == "0000:c3:00.0"
    assert discover_gpu_pci_ids(sys_root) == ("0x1002", "0x1586")

    # Explicit gpu_device_path prefers vendor/device sysfs files and normalizes uppercase hex
    explicit_dev = tmp_path / "explicit-gpu"
    _write_text(explicit_dev / "vendor", "0x1002\n")
    _write_text(explicit_dev / "device", "0x1586\n")
    _write_text(explicit_dev / "uevent", "PCI_SLOT_NAME=0000:08:00.0\n")
    assert discover_gpu_pci_bus_id(sys_root, gpu_device_path=explicit_dev) == "0000:08:00.0"
    assert discover_gpu_pci_ids(sys_root, gpu_device_path=explicit_dev) == ("0x1002", "0x1586")

    # Missing GPU device returns None cleanly
    assert discover_gpu_pci_bus_id(tmp_path / "empty-sys") is None
    assert discover_gpu_pci_ids(tmp_path / "empty-sys") is None


def test_should_honor_explicit_path_and_search_order_when_discovering_blas(tmp_path: Path) -> None:
    # Given: explicit and search-path BLAS library candidates on disk.
    first = tmp_path / "libopenblaso.so.0"
    second = tmp_path / "libopenblas.so.0"
    explicit = tmp_path / "custom-blas.so"
    second.write_bytes(b"blas-2")
    explicit.write_bytes(b"blas-explicit")

    # When: resolving BLAS with explicit paths, missing explicit paths, and search paths.
    # Then: existing explicit paths win, missing explicit returns None, and search order holds.
    assert discover_blas_library(explicit_path=explicit, search_paths=(first, second)) == explicit
    assert (
        discover_blas_library(explicit_path=tmp_path / "missing.so", search_paths=(second,)) is None
    )
    assert discover_blas_library(search_paths=(first, second)) == second

    first.write_bytes(b"blas-1")
    assert discover_blas_library(search_paths=(first, second)) == first
    assert discover_blas_library(search_paths=(tmp_path / "none.so",)) is None


def test_should_resolve_or_reject_hardware_spec_when_querying_device_catalog(
    tmp_path: Path,
) -> None:
    # Given: a fixture repo with a valid hardware catalog and Strix Halo device spec.
    repo_root = tmp_path / "repo"
    copy_hardware_config(repo_root)

    # Explicit path loads and validates
    # When: looking up specs by explicit path, catalog PCI IDs, unknown PCI, and duplicates.
    explicit_match = discover_hardware_device_spec(repo_root, explicit_path=_STRIX_SPEC_REL)
    # Then: valid lookups succeed, missing explicit raises, and unknown or ambiguous returns None.
    assert explicit_match is not None
    explicit_path, explicit_device = explicit_match
    assert explicit_path == (repo_root / _STRIX_SPEC_REL).resolve()
    assert explicit_device.pci_ids == ("0x1002", "0x1586")

    # Invalid explicit path raises BenchmarkError
    with pytest.raises(BenchmarkError):
        discover_hardware_device_spec(
            repo_root, explicit_path=Path("benchmarks/hardware/devices/missing.json")
        )

    # Catalog PCI match finds Strix Halo unambiguously (case-insensitive)
    auto_match = discover_hardware_device_spec(repo_root, gpu_pci_ids=("0x1002", "0x1586"))
    assert auto_match is not None
    assert auto_match[0] == explicit_path

    # Unknown PCI returns None
    assert discover_hardware_device_spec(repo_root, gpu_pci_ids=("0x10de", "0x2684")) is None
    assert discover_hardware_device_spec(repo_root, gpu_pci_ids=None) is None

    # Ambiguous catalog (two registered specs sharing the same PCI IDs) returns None
    duplicate_spec = repo_root / "benchmarks/hardware/devices/strix-halo-copy.json"
    doc = json.loads((repo_root / _STRIX_SPEC_REL).read_text(encoding="utf-8"))
    doc["id"] = "strix-halo-copy"
    duplicate_spec.write_text(json.dumps(doc), encoding="utf-8")
    catalog_path = repo_root / "benchmarks/hardware/catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog["groups"][0]["devices"].append("strix-halo-copy")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    assert discover_hardware_device_spec(repo_root, gpu_pci_ids=("0x1002", "0x1586")) is None
