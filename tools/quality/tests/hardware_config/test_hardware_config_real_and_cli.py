"""Tests for real hardware-config files, probe receipt links, and CLI modes."""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.hardware_config import canonical_sha256, validate_hardware_config
from kamerton_quality.hardware_config.__main__ import main

_AS_OF = datetime.date(2026, 12, 3)
_STALE_AS_OF = datetime.date(2027, 7, 1)
_PROBE_SHA = "a" * 64
_EXEC_SHA = "b" * 64
_MEAS_SHA = "c" * 64
_SHA256_HEX_LENGTH = 64
_EXPECTED_TYPE_COUNT = 13
_EXPECTED_DEVICE_COUNT = 8
_JsonMutator = Callable[[Path, Callable[[dict[str, object]], None]], None]


def test_should_validate_real_repository_files_when_as_of_is_current(repo_root: Path) -> None:
    # Given: the committed schemas and real hardware-config data files in this checkout.
    root = repo_root
    # When: full schema, semantic, format, date, and hygiene validation runs.
    report = validate_hardware_config(root, reference_date=_AS_OF)
    # Then: all 13 types and 8 devices validate with zero errors and zero warnings.
    assert report.ok
    assert report.errors == ()
    assert report.warnings == ()
    assert len(report.data_type_ids) == _EXPECTED_TYPE_COUNT
    assert len(report.device_ids) == _EXPECTED_DEVICE_COUNT
    assert "fp8_e4m3fn" in report.data_type_ids
    assert "fp8_e4m3fnuz" in report.data_type_ids
    assert "strix-halo" in report.device_ids


def test_should_compute_identical_canonical_digest_when_key_order_differs() -> None:
    # Given: two semantically identical JSON objects written with different insertion orders.
    first: dict[str, object] = {"b": 2, "a": {"y": 1, "x": 0}}
    second: dict[str, object] = {"a": {"x": 0, "y": 1}, "b": 2}
    # When: RFC 8785 canonical SHA-256 digests are computed in memory.
    first_digest = canonical_sha256(first)
    second_digest = canonical_sha256(second)
    # Then: both digests match and have 64 lowercase hexadecimal characters.
    assert first_digest == second_digest
    assert len(first_digest) == _SHA256_HEX_LENGTH


def _add_probe_and_cpu_instructions(doc: dict[str, object]) -> None:
    doc["sources"] = {
        "S1": {
            "location": "AVX-512 BF16 ISA reference",
            "retrieved": "2026-11-22",
            "title": "x86-64 ISA manual",
            "url": "https://example.invalid/x86-64-isa-manual",
            "version": "1.0",
        }
    }
    doc["measurements"] = {
        "M1": {
            "artifact_sha256": _PROBE_SHA,
            "command": "kamerton-bench hardware-limits cpu-probe",
            "date": "2026-11-22",
            "environment": {"kernel_release": "6.17.0"},
            "execution_binding_sha256": _EXEC_SHA,
            "measurement_binding_sha256": _MEAS_SHA,
            "method": "Standalone CPU OpenBLAS GEMM and copy bandwidth probe",
            "probe_schema": "kamerton:hardware-limits:cpu:report:1.0",
        }
    }
    memory = cast(dict[str, object], doc["memory"])
    bw = cast(dict[str, object], memory["bandwidth_bytes_per_second"])
    bw["measured"] = [{"kind": "measured", "measurement": "M1", "value": 64000000000}]
    peaks = cast(dict[str, object], doc["peaks_mops_per_second"])
    fp32_peaks = cast(dict[str, object], peaks["fp32"])
    vector_list = cast(list[dict[str, object]], fp32_peaks["vector"])
    vector_list[0]["measured"] = [{"kind": "measured", "measurement": "M1", "value": 1200000}]
    doc["instructions"] = {
        "bf16": {
            "conversion": {
                "entries": [
                    {
                        "accumulate": None,
                        "input_types": ["fp32"],
                        "isa_extension": "avx512_bf16",
                        "names": ["VCVTNE2PS2BF16"],
                        "output": "bf16",
                        "vector_width_bits": 512,
                    }
                ],
                "source": "S1",
                "status": "native",
            },
            "dot_product": {
                "entries": [
                    {
                        "accumulate": "fp32",
                        "input_types": ["bf16", "bf16"],
                        "isa_extension": "avx512_bf16",
                        "names": ["VDPBF16PS"],
                        "output": "fp32",
                        "vector_width_bits": 512,
                    }
                ],
                "source": "S1",
                "status": "native",
            },
        }
    }


def test_should_accept_coexisting_published_measured_and_probe_receipt_when_valid(
    hardware_repo: Path,
    mutate_json: _JsonMutator,
) -> None:
    # Given: a device carrying measured probe receipts and CPU SIMD/conversion entries.
    device_path = hardware_repo / "benchmarks/hardware/devices/desktop-ddr5-cpu.json"
    mutate_json(device_path, _add_probe_and_cpu_instructions)
    # When: the modified repository is validated.
    report = validate_hardware_config(hardware_repo, reference_date=_AS_OF)
    # Then: validation passes with zero errors and zero warnings.
    assert report.ok
    assert report.warnings == ()


def test_should_emit_json_and_enforce_stale_gate_when_cli_flags_are_passed(
    repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: the real repository checked at current date vs past the 180-day freshness window.
    current_args = ["--root", str(repo_root), "--as-of", _AS_OF.isoformat(), "--json"]
    stale_warn_args = ["--root", str(repo_root), "--as-of", _STALE_AS_OF.isoformat()]
    stale_fail_args = [*stale_warn_args, "--check-stale"]
    # When: the CLI runs in JSON mode, default stale-warning mode, and --check-stale mode.
    rc_current = main(current_args)
    parsed = json.loads(capsys.readouterr().out)
    rc_warn = main(stale_warn_args)
    warn_output = capsys.readouterr().out
    rc_fail = main(stale_fail_args)
    capsys.readouterr()
    # Then: current passes with JSON payload, stale warns with exit 0, and --check-stale exits 1.
    assert rc_current == 0
    assert parsed["ok"] is True
    assert len(parsed["device_ids"]) == _EXPECTED_DEVICE_COUNT
    assert rc_warn == 0
    assert "HW_STALE_SOURCE" in warn_output
    assert rc_fail == 1
