"""Negative controls for cross-file, data-type, device, date, and catalog semantics."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.hardware_config import validate_hardware_config

_AS_OF = datetime.date(2026, 12, 3)
_JsonMutator = Callable[[Path, Callable[[dict[str, object]], None]], None]


def test_should_refuse_invalid_data_type_invariants_when_broken(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: data-types.json with selectable tf32, colliding alias, and mismatched float width.
    types_path = hardware_repo / "benchmarks/hardware/data-types.json"

    def corrupt_types(doc: dict[str, object]) -> None:
        items = cast(list[dict[str, object]], doc["types"])
        for item in items:
            if item["id"] == "tf32":
                item["configurator_selectable"] = True
            elif item["id"] == "fp16":
                item["aliases"] = ["bfloat16"]
            elif item["id"] == "bf16":
                cast(dict[str, object], item["stored_packing"])["bits_per_block"] = 24

    mutate_json(types_path, corrupt_types)
    # When: validation runs.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: all three data-type invariants fail closed.
    codes = {finding.code for finding in report.errors}
    assert "HW_GRID_SELECTABLE_FORBIDDEN" in codes
    assert "HW_ALIAS_COLLISION" in codes
    assert "HW_FLOAT_WIDTH_MISMATCH" in codes


def test_should_refuse_id_mismatch_unknown_type_and_memory_inversion_when_mutated(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a device with mismatched id, unknown dtype in peaks, and usable > advertised memory.
    device_path = hardware_repo / "benchmarks/hardware/devices/geforce-rtx-5090.json"

    def corrupt_device(doc: dict[str, object]) -> None:
        doc["id"] = "other-card"
        mem = cast(dict[str, object], doc["memory"])
        cast(dict[str, object], mem["usable_bytes"])["value"] = 68719476736
        peaks = cast(dict[str, object], doc["peaks_mops_per_second"])
        peaks["fp4_invented"] = peaks["fp32"]

    mutate_json(device_path, corrupt_device)
    # When: validation runs.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: all three semantic errors are reported.
    codes = {finding.code for finding in report.errors}
    assert "HW_DEVICE_ID_MISMATCH" in codes
    assert "HW_USABLE_EXCEEDS_ADVERTISED" in codes
    assert "HW_UNKNOWN_TYPE_ID" in codes


def test_should_refuse_unknown_and_orphan_sources_and_measurements_when_unlinked(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a device referencing missing S99/M99 while leaving orphan S2/M9_ORPHAN unused.
    device_path = hardware_repo / "benchmarks/hardware/devices/strix-halo.json"

    def corrupt_refs(doc: dict[str, object]) -> None:
        sources = cast(dict[str, object], doc["sources"])
        sources["S2"] = {
            "location": "Unused appendix",
            "retrieved": "2026-11-20",
            "title": "Unused doc",
            "url": "https://example.invalid/unused-doc",
        }
        measurements = cast(dict[str, object], doc["measurements"])
        measurements["M9_ORPHAN"] = {
            "artifact_sha256": None,
            "command": "uname -r",
            "date": "2026-11-20",
            "method": "Unused reading",
        }
        mem = cast(dict[str, object], doc["memory"])
        cast(dict[str, object], mem["advertised_bytes"])["measurement"] = "M99"
        cast(dict[str, object], doc["architecture"])["wave_widths_source"] = "S99"

    mutate_json(device_path, corrupt_refs)
    # When: validation runs.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: unknown and orphan reference errors fire for both sources and measurements.
    codes = {finding.code for finding in report.errors}
    assert "HW_UNKNOWN_SOURCE_REF" in codes
    assert "HW_UNKNOWN_MEASUREMENT_REF" in codes
    assert "HW_ORPHAN_SOURCE" in codes
    assert "HW_ORPHAN_MEASUREMENT" in codes


def test_should_refuse_matrix_missing_tile_and_duplicate_peak_key_when_present(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a native matrix entry missing tile/accumulate and duplicate dense peak entries.
    device_path = hardware_repo / "benchmarks/hardware/devices/strix-halo.json"

    def corrupt_instructions_and_peaks(doc: dict[str, object]) -> None:
        inst = cast(dict[str, object], doc["instructions"])
        bf16_mat = cast(dict[str, object], cast(dict[str, object], inst["bf16"])["matrix"])
        entry = cast(list[dict[str, object]], bf16_mat["entries"])[0]
        del entry["tile"]
        entry["accumulate"] = None
        peaks = cast(dict[str, object], doc["peaks_mops_per_second"])
        bf16_peaks = cast(list[dict[str, object]], cast(dict[str, object], peaks["bf16"])["matrix"])
        bf16_peaks.append(dict(bf16_peaks[0]))

    mutate_json(device_path, corrupt_instructions_and_peaks)
    # When: validation runs.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: missing tile, missing accumulate, and duplicate peak errors are emitted.
    codes = {finding.code for finding in report.errors}
    assert "HW_MATRIX_TILE_MISSING" in codes
    assert "HW_MATRIX_ACCUMULATE_MISSING" in codes
    assert "HW_DUPLICATE_PEAK_KEY" in codes


@pytest.mark.parametrize(
    ("bad_date", "expected_code"),
    [
        pytest.param("2026-02-30", "HW_INVALID_DATE", id="impossible-calendar-date"),
        pytest.param("2027-01-01", "HW_FUTURE_DATE", id="future-retrieval-date"),
    ],
)
def test_should_refuse_invalid_or_future_dates_when_recorded_in_source(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
    bad_date: str,
    expected_code: str,
) -> None:
    # Given: a device source carrying an impossible or future retrieval date.
    device_path = hardware_repo / "benchmarks/hardware/devices/h100-sxm.json"

    def set_bad_date(doc: dict[str, object]) -> None:
        cast(dict[str, dict[str, object]], doc["sources"])["S1"]["retrieved"] = bad_date

    mutate_json(device_path, set_bad_date)
    # When: validation runs against the fixed reference date.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: date validation fails with the expected error code.
    assert not report.ok
    assert any(finding.code == expected_code for finding in report.errors)


def test_should_refuse_catalog_orphans_duplicates_and_compare_bounds_when_broken(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: catalog.json with missing, duplicate, and unknown device ids plus inverted limits.
    catalog_path = hardware_repo / "benchmarks/hardware/catalog.json"

    def corrupt_catalog(doc: dict[str, object]) -> None:
        groups = cast(list[dict[str, object]], doc["groups"])
        groups[0]["devices"] = ["strix-halo", "missing-gpu"]
        groups[3]["devices"] = ["strix-halo"]
        doc["compare_limits"] = {"max": 2, "min": 3}

    mutate_json(catalog_path, corrupt_catalog)
    # When: validation checks catalog closed membership and compare limits.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: unknown device, duplicate device, orphan device, and inverted limits all fail closed.
    codes = {finding.code for finding in report.errors}
    assert "HW_CATALOG_UNKNOWN_DEVICE" in codes
    assert "HW_CATALOG_DUPLICATE_DEVICE" in codes
    assert "HW_ORPHAN_DEVICE" in codes
    assert "HW_COMPARE_LIMITS_INVERTED" in codes
    assert "HW_DEFAULT_COMPARE_BOUNDS" in codes


def test_should_refuse_missing_kind_in_measured_slot_and_null_source_url_when_present(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: measured bandwidth missing kind, measured in published slot, and null source url.
    strix_path = hardware_repo / "benchmarks/hardware/devices/strix-halo.json"

    def corrupt_measured_and_url(doc: dict[str, object]) -> None:
        memory = cast(dict[str, dict[str, object]], doc["memory"])
        bw = memory["bandwidth_bytes_per_second"]
        bw["measured"] = [{"measurement": "M1", "value": 210000000000}]
        bw["published"] = {"kind": "measured", "measurement": "M1", "value": 210000000000}
        cast(dict[str, dict[str, object]], doc["sources"])["S1"]["url"] = None

    mutate_json(strix_path, corrupt_measured_and_url)
    # When: validation runs against the tightened Draft 2020-12 device schema.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: all three schema violations are rejected fail-closed.
    schema_messages = [
        finding.message for finding in report.errors if finding.code == "HW_SCHEMA_ERROR"
    ]
    assert any("bandwidth_bytes_per_second/measured/0" in msg for msg in schema_messages)
    assert any("bandwidth_bytes_per_second/published" in msg for msg in schema_messages)
    assert any("sources/S1/url" in msg for msg in schema_messages)


def test_should_refuse_unknown_pci_ids_measurement_when_unlinked(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: strix-halo.json initially valid with M3 on architecture.pci_ids and null/unspecified
    # FP16 accumulate/sparsity/clock_basis, then mutated to point pci_ids at an unknown M99.
    initial = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    assert initial.ok and initial.errors == () and initial.warnings == ()
    strix_path = hardware_repo / "benchmarks/hardware/devices/strix-halo.json"

    def corrupt_pci_measurement(doc: dict[str, object]) -> None:
        arch = cast(dict[str, dict[str, object]], doc["architecture"])
        arch["pci_ids"]["measurement"] = "M99"

    mutate_json(strix_path, corrupt_pci_measurement)
    # When: validation runs against the mutated pci_ids measurement reference.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: unknown measurement and orphaned M3 fail closed.
    codes = {finding.code for finding in report.errors}
    assert "HW_UNKNOWN_MEASUREMENT_REF" in codes
    assert "HW_ORPHAN_MEASUREMENT" in codes
