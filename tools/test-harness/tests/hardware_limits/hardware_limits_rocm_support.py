"""Derived fixture for standalone executed-roof report verification tests."""

from __future__ import annotations

import hashlib
import json
import statistics
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_benchmark.hardware_limits.schemas import JsonObject, JsonValue

from hardware_limits.hardware_limits_binding_support import probe_measurement_fields
from hardware_limits.hardware_limits_source_support import create_probe_source

_BINDING_DOMAIN = "kamerton-diagnostic-rocm-execution-binding-v1"
_MEASUREMENT_BINDING_DOMAIN = "kamerton-diagnostic-rocm-measurement-binding-v1"
_SAMPLE_COUNT = 8


@dataclass(slots=True)
class RoofProbeFixture:
    """Mutable negative-control fixture with real executable bytes."""

    repository_root: Path
    report_path: Path
    executable_path: Path
    executable_evidence_path: Path
    document: JsonObject

    def write(self) -> Path:
        """Commit the current test document as strict JSON."""

        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(
            json.dumps(self.document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return self.report_path


def create_roof_probe_fixture(tmp_path: Path) -> RoofProbeFixture:
    """Create one complete report whose every derived number reproduces."""

    repository_root = tmp_path / "repository"
    executable_relative = "benchmarks/rocm-roof-probe/build/rocm-roof-probe"
    executable_path = repository_root.joinpath(*executable_relative.split("/"))
    executable_path.parent.mkdir(parents=True)
    executable_bytes = b"host-only roof-probe executable fixture\n"
    executable_path.write_bytes(executable_bytes)
    executable_sha256 = hashlib.sha256(executable_bytes).hexdigest()
    evidence_relative = f"benchmark-results/roofs/evidence/rocm-roof-probe/{executable_sha256}"
    executable_evidence_path = repository_root.joinpath(*evidence_relative.split("/"))
    executable_evidence_path.parent.mkdir(parents=True)
    executable_evidence_path.write_bytes(executable_bytes)
    execution_binding = _execution_binding(
        executable_relative,
        evidence_relative,
        executable_sha256,
        len(executable_bytes),
        repository_root,
    )
    binding_sha256 = cast(str, execution_binding["sha256"])
    compute_operations = 2 * 512 * 384 * 256
    transferred_bytes = 2 * 4096
    document: JsonObject = {
        "schema_version": "2.0",
        "policy_id": "diagnostic_rocm_roofs_v1",
        "evidence_kind": "executed_probe",
        "session_id": "roof-session-test-v1",
        "execution_binding": execution_binding,
        "measurement_binding": {
            "algorithm": "sha256-nul-delimited-v1",
            "sha256": "0" * 64,
        },
        "compute": _compute_probe(binding_sha256, compute_operations),
        "memory_bandwidth": _bandwidth_probe(binding_sha256, transferred_bytes),
    }
    measurement_sha256 = recompute_measurement_binding_sha256(document)
    _object(document, "measurement_binding")["sha256"] = measurement_sha256
    _object(document, "compute")["measurement_binding_sha256"] = measurement_sha256
    _object(document, "memory_bandwidth")["measurement_binding_sha256"] = measurement_sha256
    return RoofProbeFixture(
        repository_root,
        repository_root / "artifacts" / "roof-report.json",
        executable_path,
        executable_evidence_path,
        document,
    )


def recompute_binding_sha256(document: JsonObject) -> str:
    """Reproduce the versioned binding after a deliberate identity mutation."""

    executable = _object(document, "executable")
    device = _object(document, "device")
    runtime = _object(document, "runtime")
    fields = (
        _BINDING_DOMAIN,
        cast(str, executable["executed_repository_relative_path"]),
        cast(str, executable["evidence_repository_relative_path"]),
        cast(str, executable["sha256"]),
        cast(str, executable["byte_count"]),
        str(device["ordinal"]),
        cast(str, device["name"]),
        cast(str, device["architecture"]),
        cast(str, device["pci_bus_id"]),
        cast(str, device["total_global_memory_bytes"]),
        cast(str, device["l2_cache_bytes"]),
        cast(str, runtime["hip_runtime_version"]),
        cast(str, runtime["hip_driver_version"]),
        cast(str, runtime["rocblas_version"]),
        *(
            cast(str, runtime[field])
            for field in (
                "compiler_id",
                "compiler_version",
                "build_type",
                "kernel_release",
                "byte_order",
            )
        ),
        *(
            cast(str, _object(runtime, role)[field])
            for role in ("hip_library", "rocblas_library")
            for field in ("loaded_absolute_path", "sha256", "byte_count")
        ),
        json.dumps(document["source"], sort_keys=True, separators=(",", ":"), ensure_ascii=True),
    )
    serialized = b"\0".join(field.encode("utf-8") for field in fields) + b"\0"
    return hashlib.sha256(serialized).hexdigest()


def recompute_measurement_binding_sha256(document: JsonObject) -> str:
    """Reproduce the settings digest used by the native producer and neutral verifier."""

    execution_binding = _object(document, "execution_binding")
    fields = (
        _MEASUREMENT_BINDING_DOMAIN,
        cast(str, document["session_id"]),
        cast(str, execution_binding["sha256"]),
        *probe_measurement_fields(document),
    )
    serialized = b"\0".join(field.encode("utf-8") for field in fields) + b"\0"
    return hashlib.sha256(serialized).hexdigest()


def _execution_binding(
    executed_path: str,
    evidence_path: str,
    sha256: str,
    byte_count: int,
    repository_root: Path,
) -> JsonObject:
    library_path = repository_root / executed_path
    binding: JsonObject = {
        "source": create_probe_source(repository_root, "rocm"),
        "algorithm": "sha256-nul-delimited-v1",
        "sha256": "0" * 64,
        "executable": {
            "executed_repository_relative_path": executed_path,
            "evidence_repository_relative_path": evidence_path,
            "sha256": sha256,
            "byte_count": str(byte_count),
        },
        "device": {
            "ordinal": 0,
            "name": "AMD Radeon Test Device",
            "architecture": "gfx1201",
            "pci_bus_id": "0000:03:00.0",
            "total_global_memory_bytes": "34342961152",
            "l2_cache_bytes": "2048",
        },
        "runtime": {
            "hip_runtime_version": "70200000",
            "hip_driver_version": "70200000",
            "rocblas_version": "5.2.0.70204-test",
            "compiler_id": "Clang",
            "compiler_version": "22.1.8",
            "build_type": "Release",
            "kernel_release": "test-kernel",
            "byte_order": "little",
            "hip_library": {
                "loaded_absolute_path": str(library_path),
                "sha256": sha256,
                "byte_count": str(byte_count),
            },
            "rocblas_library": {
                "loaded_absolute_path": str(library_path),
                "sha256": sha256,
                "byte_count": str(byte_count),
            },
        },
    }
    binding["sha256"] = recompute_binding_sha256(binding)
    return binding


def _compute_probe(binding_sha256: str, operations: int) -> JsonObject:
    durations = tuple(
        12_000_000 + sample_number * 100_000 for sample_number in range(_SAMPLE_COUNT)
    )
    return {
        "probe_id": "rocm-rocblas-gemm-v2",
        "kind": "synchronized_rocblas_gemm",
        "execution_binding_sha256": binding_sha256,
        "measurement_binding_sha256": "0" * 64,
        "synchronization": "host_monotonic_raw_clock_with_stream_sync",
        "datatype": "fp32",
        "accumulation_datatype": "fp32",
        "output_datatype": "fp32",
        "matrix_order": "column_major",
        "transpose_left": False,
        "transpose_right": False,
        "alpha": 1,
        "beta": 0,
        "dimensions": {"rows": "512", "columns": "384", "contraction": "256"},
        "operations_per_iteration": str(operations),
        "correctness_witness": {
            "kind": "complete_dense_ones_output_sha256",
            "poison_all_output_elements": True,
            "expected_output_sha256": hashlib.sha256(
                struct.pack("<f", 256.0) * (512 * 384)
            ).hexdigest(),
            "observed_output_sha256": [
                hashlib.sha256(struct.pack("<f", 256.0) * (512 * 384)).hexdigest()
            ]
            * _SAMPLE_COUNT,
            "validated_sample_count": _SAMPLE_COUNT,
        },
        "raw_samples": _raw_samples(durations, operations, iterations=4),
    }


def _bandwidth_probe(binding_sha256: str, transferred_bytes: int) -> JsonObject:
    durations = tuple(
        18_000_000 + sample_number * 125_000 for sample_number in range(_SAMPLE_COUNT)
    )
    buffer_bytes = transferred_bytes // 2
    return {
        "probe_id": "rocm-device-copy-bandwidth-v1",
        "kind": "synchronized_device_to_device_copy",
        "execution_binding_sha256": binding_sha256,
        "measurement_binding_sha256": "0" * 64,
        "synchronization": "host_monotonic_raw_clock_with_stream_sync",
        "copy_direction": "same_device_device_to_device",
        "source_and_destination_disjoint": True,
        "buffer_bytes": str(buffer_bytes),
        "read_bytes_per_iteration": str(buffer_bytes),
        "written_bytes_per_iteration": str(buffer_bytes),
        "transferred_bytes_per_iteration": str(transferred_bytes),
        "correctness_witness": {
            "kind": "complete_copy_sha256",
            "poison_all_destination_bytes": True,
            "expected_output_sha256": hashlib.sha256(b"\x5a" * buffer_bytes).hexdigest(),
            "observed_output_sha256": [hashlib.sha256(b"\x5a" * buffer_bytes).hexdigest()]
            * _SAMPLE_COUNT,
            "validated_sample_count": _SAMPLE_COUNT,
        },
        "raw_samples": _raw_samples(durations, transferred_bytes, iterations=16),
    }


def _raw_samples(durations: tuple[int, ...], work: int, *, iterations: int) -> JsonObject:
    rates = tuple(work * iterations * 1_000_000_000.0 / duration for duration in durations)
    return {
        "warmup_iterations": 2,
        "iterations_per_sample": iterations,
        "sample_durations_nanoseconds": [str(value) for value in durations],
        "samples_per_second": list(rates),
        "median_per_second": float(statistics.median(rates)),
    }


def _object(document: JsonObject, field_name: str) -> JsonObject:
    return cast(dict[str, JsonValue], document[field_name])


__all__ = [
    "RoofProbeFixture",
    "create_roof_probe_fixture",
    "recompute_binding_sha256",
    "recompute_measurement_binding_sha256",
]
