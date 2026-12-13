"""Negative controls for strict file loading, schemas, formatting, and publication hygiene."""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.hardware_config import validate_hardware_config
from kamerton_quality.hardware_config.hygiene import hygiene_findings

_AS_OF = datetime.date(2026, 12, 3)
_OVER_SAFE_INT = (1 << 53) + 1
_UNEXPECTED_ENTRY_COUNT = 2
_JsonMutator = Callable[[Path, Callable[[dict[str, object]], None]], None]


@pytest.mark.parametrize(
    ("raw_text", "expected_code"),
    [
        pytest.param('{"schema": "x", "schema": "y"}\n', "HW_STRICT_JSON", id="duplicate-key"),
        pytest.param('{"value": NaN}\n', "HW_STRICT_JSON", id="nonfinite-nan"),
        pytest.param("[]\n", "HW_NOT_OBJECT", id="root-array"),
    ],
)
def test_should_refuse_malformed_strict_json_when_loading_catalog(
    hardware_repo: Path, raw_text: str, expected_code: str
) -> None:
    # Given: a catalog.json containing duplicate keys, NaN, or a non-object root.
    (hardware_repo / "benchmarks/hardware/catalog.json").write_text(raw_text, encoding="utf-8")
    # When: validation runs on the repository.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: loading fails closed with the expected strict-JSON error code.
    assert not report.ok
    assert any(finding.code == expected_code for finding in report.errors)


def test_should_refuse_utf8_bom_and_non_canonical_pretty_format_when_edited(
    hardware_repo: Path,
) -> None:
    # Given: a BOM-prefixed catalog and a compact single-line device file.
    catalog_path = hardware_repo / "benchmarks/hardware/catalog.json"
    catalog_path.write_bytes(b"\xef\xbb\xbf" + catalog_path.read_bytes())
    device_path = hardware_repo / "benchmarks/hardware/devices/h100-sxm.json"
    compact = json.dumps(json.loads(device_path.read_text(encoding="utf-8")), separators=(",", ":"))
    device_path.write_text(compact + "\n", encoding="utf-8")
    # When: validation runs.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: both HW_JSON_BOM and HW_JSON_FORMAT are reported.
    codes = {finding.code for finding in report.errors}
    assert "HW_JSON_BOM" in codes
    assert "HW_JSON_FORMAT" in codes


def test_should_refuse_symlinks_and_unexpected_entries_when_scanning_devices_dir(
    hardware_repo: Path,
) -> None:
    # Given: a symlink and a stray non-JSON text file placed inside devices/.
    devices_dir = hardware_repo / "benchmarks/hardware/devices"
    (devices_dir / "link-device.json").symlink_to(devices_dir / "strix-halo.json")
    (devices_dir / "notes.txt").write_text("stray\n", encoding="utf-8")
    # When: validation scans the closed devices/ directory.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: both entries are rejected as HW_UNEXPECTED_DEVICE_ENTRY.
    unexpected = [
        finding for finding in report.errors if finding.code == "HW_UNEXPECTED_DEVICE_ENTRY"
    ]
    assert len(unexpected) == _UNEXPECTED_ENTRY_COUNT


def test_should_refuse_bare_number_and_safe_int_overflow_when_schema_checked(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a device with a bare integer memory figure and another exceeding 2^53 - 1 MOPS.
    rtx_path = hardware_repo / "benchmarks/hardware/devices/geforce-rtx-5080.json"

    def inject_bare_number(doc: dict[str, object]) -> None:
        cast(dict[str, object], doc["memory"])["advertised_bytes"] = 17179869184

    mutate_json(rtx_path, inject_bare_number)

    h100_path = hardware_repo / "benchmarks/hardware/devices/h100-sxm.json"

    def inject_overflow(doc: dict[str, object]) -> None:
        peaks = cast(dict[str, object], doc["peaks_mops_per_second"])
        fp32_vec = cast(list[dict[str, object]], cast(dict[str, object], peaks["fp32"])["vector"])
        cast(dict[str, object], fp32_vec[0]["published"])["value"] = _OVER_SAFE_INT

    mutate_json(h100_path, inject_overflow)
    # When: validation runs against the Draft 2020-12 device schema.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: both files fail schema validation.
    bad_paths = {finding.path for finding in report.errors if finding.code == "HW_SCHEMA_ERROR"}
    assert "benchmarks/hardware/devices/geforce-rtx-5080.json" in bad_paths
    assert "benchmarks/hardware/devices/h100-sxm.json" in bad_paths


def test_should_refuse_unversioned_schema_and_implemented_field_when_present(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a device using /1 instead of /v1 and data-types.json storing an implemented flag.
    device_path = hardware_repo / "benchmarks/hardware/devices/dgx-spark.json"
    mutate_json(device_path, lambda doc: doc.__setitem__("schema", "kamerton.hardware-device/1"))
    types_path = hardware_repo / "benchmarks/hardware/data-types.json"

    def add_implemented(doc: dict[str, object]) -> None:
        cast(list[dict[str, object]], doc["types"])[0]["implemented"] = True

    mutate_json(types_path, add_implemented)
    # When: validation runs.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: both files fail with HW_SCHEMA_ERROR.
    bad_paths = {finding.path for finding in report.errors if finding.code == "HW_SCHEMA_ERROR"}
    assert "benchmarks/hardware/devices/dgx-spark.json" in bad_paths
    assert "benchmarks/hardware/data-types.json" in bad_paths


@pytest.mark.parametrize(
    ("leaked_text", "expected_leak"),
    [
        pytest.param(
            "run " + "/" + "/".join(("opt", "work", "probe.json")),
            "/" + "/".join(("opt", "work", "probe.json")),
            id="posix-machine-path",
        ),
        pytest.param(
            r"run C:\work\probe.json",
            r"C:\work\probe.json",
            id="windows-machine-path",
        ),
    ],
)
def test_should_refuse_publication_hygiene_leaks_when_present_in_device_text(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
    leaked_text: str,
    expected_leak: str,
) -> None:
    # Given: a device note containing a host machine path.
    device_path = hardware_repo / "benchmarks/hardware/devices/dgx-spark.json"

    def plant_leak(doc: dict[str, object]) -> None:
        cast(dict[str, object], doc["memory"])["note"] = leaked_text

    mutate_json(device_path, plant_leak)
    # When: validation scans the device document.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: a machine-path hygiene finding names the exact file, pointer, and leaked path.
    assert not report.ok
    hygiene = [finding for finding in report.errors if finding.code == "HW_HYGIENE_MACHINE_PATH"]
    assert len(hygiene) == 1
    assert hygiene[0].path == "benchmarks/hardware/devices/dgx-spark.json"
    assert hygiene[0].message == f"memory/note: forbidden machine path '{expected_leak}'"


def test_should_refuse_hygiene_leaks_when_hidden_in_environment_object_keys(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a measurement environment object key carrying a host machine path.
    device_path = hardware_repo / "benchmarks/hardware/devices/strix-halo.json"
    machine_key = "/" + "/".join(("home", "alice", "secret_run"))
    planted: dict[str, object] = {}

    def plant_env_key_leaks(doc: dict[str, object]) -> None:
        measurements = cast(dict[str, dict[str, object]], doc["measurements"])
        measurements["M1"]["environment"] = {machine_key: "v1"}
        planted.update(doc)

    mutate_json(device_path, plant_env_key_leaks)
    # When: the file is validated, and its keys are scanned on their own.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    scanned = hygiene_findings(planted, "devices/strix-halo.json")
    # Then: the closed environment refuses the unknown key, and the scan of object keys
    # names the exact file, key pointer, and leaked machine path.
    schema_errors = [finding for finding in report.errors if finding.code == "HW_SCHEMA_ERROR"]
    assert any("environment" in finding.message for finding in schema_errors)
    assert len(scanned) == 1
    assert scanned[0].code == "HW_HYGIENE_MACHINE_PATH"
    assert scanned[0].path == "devices/strix-halo.json"
    assert scanned[0].message == (
        f"measurements/M1/environment/{machine_key} (key): forbidden machine path '{machine_key}'"
    )


def test_should_refuse_integral_json_floats_when_exceeding_or_matching_advertised_memory(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a device carrying integral JSON float values (including usable > advertised).
    device_path = hardware_repo / "benchmarks/hardware/devices/h100-sxm.json"

    def plant_floats(doc: dict[str, object]) -> None:
        memory = cast(dict[str, dict[str, object]], doc["memory"])
        memory["advertised_bytes"]["value"] = 85899345920.0
        memory["usable_bytes"]["value"] = 999999999999.0

    mutate_json(device_path, plant_floats)
    # When: validation loads and checks the repository fail-closed.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: loading rejects floating-point numbers with HW_FLOAT_FORBIDDEN.
    assert not report.ok
    assert any(finding.code == "HW_FLOAT_FORBIDDEN" for finding in report.errors)
