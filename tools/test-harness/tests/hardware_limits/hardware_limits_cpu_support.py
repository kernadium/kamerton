"""Derived fixture for standalone Linux CPU roof-report verification tests."""

from __future__ import annotations

import hashlib
import json
import statistics
import struct
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from typing import cast

from kamerton_benchmark.hardware_limits.schemas import JsonObject, JsonValue

from hardware_limits.hardware_limits_binding_support import probe_measurement_fields
from hardware_limits.hardware_limits_fitness_support import (
    create_fitness_document,
    fitness_binding_fields,
)
from hardware_limits.hardware_limits_source_support import create_probe_source

_EXECUTION_DOMAIN = "kamerton-linux-cpu-roof-execution-binding-v1"
_MEASUREMENT_DOMAIN = "kamerton-diagnostic-cpu-measurement-binding-v1"
_SAMPLES = 8


@dataclass(slots=True)
class CpuRoofProbeFixture:
    """Mutable negative-control fixture with real executable and runtime bytes."""

    repository_root: Path
    report_path: Path
    executable_path: Path
    blas_path: Path
    openmp_path: Path
    executable_evidence_path: Path
    blas_evidence_path: Path
    openmp_evidence_path: Path
    document: JsonObject

    def write(self) -> Path:
        """Write the current test document as strict JSON."""

        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(
            json.dumps(self.document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return self.report_path


def create_cpu_roof_probe_fixture(
    tmp_path: Path, executable_bytes: bytes = b"CPU roof executable fixture\n"
) -> CpuRoofProbeFixture:
    """Create one complete report whose identities and raw measurements reproduce."""

    root = tmp_path / "repository"
    executable_relative = "benchmarks/cpu-roof-probe/build/cpu-roof-probe"
    executable = root.joinpath(*executable_relative.split("/"))
    executable.parent.mkdir(parents=True)
    executable.write_bytes(executable_bytes)
    libraries = root / "fixture-libraries"
    libraries.mkdir()
    blas = (libraries / "libopenblas-fixture.so").resolve()
    openmp = (libraries / "libgomp-fixture.so").resolve()
    blas.write_bytes(b"OpenBLAS fixture bytes\n")
    openmp.write_bytes(b"OpenMP fixture bytes\n")
    execution_binding = _execution_binding(
        executable_relative,
        executable,
        blas,
        openmp,
        root,
    )
    execution_sha = cast(str, execution_binding["sha256"])
    state = _machine_state()
    document: JsonObject = {
        "schema_version": "2.0",
        "policy_id": "diagnostic_cpu_roofs_v1",
        "evidence_kind": "executed_probe",
        "session_id": "cpu-roof-host-test-v1",
        "execution_binding": execution_binding,
        "measurement_binding": {
            "algorithm": "sha256-nul-delimited-v1",
            "sha256": "0" * 64,
        },
        "machine_state": {"before": state, "after": json.loads(json.dumps(state))},
        "fitness": create_fitness_document(),
        "compute": _compute(execution_sha),
        "memory_bandwidth": _bandwidth(execution_sha),
    }
    measurement_sha = recompute_measurement_binding_sha256(document)
    _object(document, "measurement_binding")["sha256"] = measurement_sha
    _object(document, "compute")["measurement_binding_sha256"] = measurement_sha
    _object(document, "memory_bandwidth")["measurement_binding_sha256"] = measurement_sha
    runtime = _object(execution_binding, "runtime")
    return CpuRoofProbeFixture(
        repository_root=root,
        report_path=root / "artifacts" / "cpu-roof-report.json",
        executable_path=executable,
        blas_path=blas,
        openmp_path=openmp,
        executable_evidence_path=_evidence_path(root, _object(execution_binding, "executable")),
        blas_evidence_path=_evidence_path(root, _object(runtime, "blas_library")),
        openmp_evidence_path=_evidence_path(root, _object(runtime, "openmp_library")),
        document=document,
    )


def recompute_execution_binding_sha256(document: JsonObject) -> str:
    """Reproduce the native execution-binding digest after a deliberate mutation."""

    executable = _object(document, "executable")
    platform = _object(document, "platform")
    cpu = _object(document, "cpu")
    build = _object(document, "build")
    runtime = _object(document, "runtime")
    topology = tuple(
        cast(JsonObject, value) for value in cast(list[JsonValue], cpu["selected_topology"])
    )
    fields = (
        _EXECUTION_DOMAIN,
        cast(str, executable["executed_repository_relative_path"]),
        cast(str, executable["evidence_repository_relative_path"]),
        cast(str, executable["sha256"]),
        cast(str, executable["byte_count"]),
        cast(str, platform["operating_system"]),
        cast(str, platform["kernel_release"]),
        cast(str, platform["machine"]),
        cast(str, platform["libc_version"]),
        cast(str, platform["byte_order"]),
        cast(str, cpu["vendor_id"]),
        cast(str, cpu["model_name"]),
        cast(str, cpu["architecture"]),
        cast(str, cpu["online_cpu_list"]),
        cast(str, cpu["allowed_cpu_list"]),
        cast(str, cpu["selected_cpu_list"]),
        str(len(topology)),
        cast(str, cpu["online_logical_cpu_count"]),
        cast(str, cpu["selected_logical_cpu_count"]),
        cast(str, cpu["selected_physical_core_count"]),
        cast(str, cpu["selected_socket_count"]),
        cast(str, cpu["numa_node_list"]),
        cast(str, cpu["numa_node_count"]),
        cast(str, cpu["aggregate_last_level_cache_bytes"]),
        cast(str, cpu["isa_flags"]),
        cast(str, cpu["isa_flags_sha256"]),
        cast(str, build["project_version"]),
        cast(str, build["build_type"]),
        cast(str, build["compiler_id"]),
        cast(str, build["compiler_version"]),
        cast(str, build["cxx_standard"]),
        cast(str, build["openmp_spec_date"]),
        cast(str, runtime["blas_implementation"]),
        cast(str, runtime["blas_config"]),
        cast(str, runtime["blas_core_name"]),
        cast(str, runtime["blas_parallel_kind"]),
        str(runtime["blas_thread_count"]),
        cast(str, runtime["openmp_proc_bind"]),
        *(
            str(entry[field_name])
            for entry in topology
            for field_name in ("cpu", "core_id", "package_id", "numa_node_id")
        ),
        *_file_fields(_object(runtime, "blas_library")),
        *_file_fields(_object(runtime, "openmp_library")),
        json.dumps(document["source"], sort_keys=True, separators=(",", ":"), ensure_ascii=True),
    )
    return _digest(fields)


def recompute_measurement_binding_sha256(document: JsonObject) -> str:
    """Reproduce the native measurement-settings and stable-policy digest."""

    binding = _object(document, "execution_binding")
    cpu = _object(binding, "cpu")
    compute = _object(document, "compute")
    state = _object(document, "machine_state")
    fields = (
        _MEASUREMENT_DOMAIN,
        cast(str, document["session_id"]),
        cast(str, binding["sha256"]),
        str(compute["thread_count"]),
        cast(str, cpu["selected_cpu_list"]),
        *probe_measurement_fields(document),
        *_state_fields(_object(state, "before")),
        *_state_fields(_object(state, "after")),
        *fitness_binding_fields(_object(document, "fitness")),
    )
    return _digest(fields)


def _execution_binding(
    executable_relative: str,
    executable: Path,
    blas: Path,
    openmp: Path,
    repository_root: Path,
) -> JsonObject:
    evidence_root = repository_root / "artifacts" / "cpu-roof-evidence" / "sha256"
    evidence_root.mkdir(parents=True)
    flags = "avx avx2 avx512f fma"
    binding: JsonObject = {
        "source": create_probe_source(repository_root, "cpu"),
        "algorithm": "sha256-nul-delimited-v1",
        "sha256": "0" * 64,
        "executable": _repository_file(
            executable_relative,
            executable,
            repository_root,
            evidence_root,
        ),
        "platform": {
            "operating_system": "Linux",
            "kernel_release": "6.17.0-fixture",
            "machine": "x86_64",
            "libc_version": "2.42",
            "byte_order": "little",
        },
        "cpu": {
            "vendor_id": "AuthenticAMD",
            "model_name": "Fixture CPU",
            "architecture": "x86_64",
            "online_cpu_list": "0-3",
            "allowed_cpu_list": "0,2",
            "selected_cpu_list": "0,2",
            "selected_topology": [
                {"cpu": 0, "core_id": 0, "package_id": 0, "numa_node_id": 0},
                {"cpu": 2, "core_id": 1, "package_id": 0, "numa_node_id": 0},
            ],
            "online_logical_cpu_count": "4",
            "selected_logical_cpu_count": "2",
            "selected_physical_core_count": "2",
            "selected_socket_count": "1",
            "numa_node_list": "0",
            "numa_node_count": "1",
            "aggregate_last_level_cache_bytes": "1024",
            "isa_flags": flags,
            "isa_flags_sha256": hashlib.sha256(flags.encode()).hexdigest(),
        },
        "build": {
            "project_version": "1.1.0",
            "build_type": "Release",
            "compiler_id": "GNU",
            "compiler_version": "16.1.1",
            "cxx_standard": "202002",
            "openmp_spec_date": "202111",
        },
        "runtime": {
            "blas_implementation": "OpenBLAS",
            "blas_config": "OpenBLAS 0.3.29 USE_OPENMP",
            "blas_core_name": "ZEN",
            "blas_parallel_kind": "openmp",
            "blas_thread_count": 2,
            "openmp_proc_bind": "true",
            "blas_library": _absolute_file(blas, repository_root, evidence_root),
            "openmp_library": _absolute_file(openmp, repository_root, evidence_root),
        },
    }
    binding["sha256"] = recompute_execution_binding_sha256(binding)
    return binding


def _machine_state() -> JsonObject:
    frequencies: list[JsonValue] = [
        {
            "cpu": cpu,
            "governor": "performance",
            "energy_performance_preference": "performance",
            "scaling_min_frequency_khz": "2000000",
            "scaling_max_frequency_khz": "5000000",
            "scaling_current_frequency_khz": "4500000",
        }
        for cpu in (0, 2)
    ]
    return {"process_affinity_cpu_list": "0,2", "load_average_1m": 0.25, "frequencies": frequencies}


def _compute(binding_sha256: str) -> JsonObject:
    operations = 2 * 8 * 8 * 8
    durations = tuple(1_000_000 + index * 10_000 for index in range(_SAMPLES))
    output_sha = hashlib.sha256(struct.pack("<f", 8.0) * 64).hexdigest()
    return {
        "probe_id": "cpu-openblas-gemm-v2",
        "kind": "synchronized_cblas_gemm",
        "execution_binding_sha256": binding_sha256,
        "measurement_binding_sha256": "0" * 64,
        "synchronization": "blocking_cpu_call_with_monotonic_raw_clock",
        "datatype": "fp32",
        "accumulation_datatype": "fp32",
        "output_datatype": "fp32",
        "matrix_order": "row_major",
        "transpose_left": False,
        "transpose_right": False,
        "alpha": 1,
        "beta": 0,
        "thread_count": 2,
        "dimensions": {"rows": "8", "columns": "8", "contraction": "8"},
        "operations_per_iteration": str(operations),
        "correctness_witness": {
            "kind": "poisoned_full_output_sha256",
            "poison_bit_pattern": "0x7fc00001",
            "output_element_index": "0",
            "expected_value": 8,
            "observed_values": [8] * _SAMPLES,
            "expected_output_sha256": output_sha,
            "observed_output_sha256": [output_sha] * _SAMPLES,
            "validated_sample_count": _SAMPLES,
        },
        "raw_samples": _raw_samples(durations, operations, 4),
    }


def _bandwidth(binding_sha256: str) -> JsonObject:
    buffer_bytes = 4096
    transferred = buffer_bytes * 2
    offsets = (0, buffer_bytes // 2, buffer_bytes - 1)
    boundaries = tuple(_source_byte(offset) for offset in offsets)
    source = bytes(_source_byte(index) for index in range(buffer_bytes))
    source_sha = hashlib.sha256(source).hexdigest()
    durations = tuple(2_000_000 + index * 20_000 for index in range(_SAMPLES))
    return {
        "probe_id": "cpu-openmp-disjoint-copy-dram-v1",
        "kind": "synchronized_parallel_disjoint_copy",
        "execution_binding_sha256": binding_sha256,
        "measurement_binding_sha256": "0" * 64,
        "synchronization": "blocking_openmp_team_with_monotonic_raw_clock",
        "memory_scope": "dram_working_set_exceeds_aggregate_last_level_cache",
        "traffic_convention": "semantic_source_read_plus_destination_write",
        "thread_count": 2,
        "source_and_destination_disjoint": True,
        "buffer_bytes": str(buffer_bytes),
        "working_set_bytes": str(buffer_bytes * 2),
        "aggregate_last_level_cache_bytes": "1024",
        "minimum_working_set_to_llc_ratio": "4",
        "read_bytes_per_iteration": str(buffer_bytes),
        "written_bytes_per_iteration": str(buffer_bytes),
        "transferred_bytes_per_iteration": str(transferred),
        "correctness_witness": {
            "kind": "poisoned_destination_full_sha256",
            "poison_offsets": [str(value) for value in offsets],
            "poison_bytes": [value ^ 0xFF for value in boundaries],
            "expected_boundary_bytes": list(boundaries),
            "observed_boundary_bytes": [list(values) for values in repeat(boundaries, _SAMPLES)],
            "source_sha256": source_sha,
            "observed_destination_sha256": [source_sha] * _SAMPLES,
            "validated_sample_count": _SAMPLES,
        },
        "raw_samples": _raw_samples(durations, transferred, 8),
    }


def _raw_samples(durations: tuple[int, ...], work: int, iterations: int) -> JsonObject:
    rates = tuple(work * iterations * 1_000_000_000.0 / duration for duration in durations)
    return {
        "warmup_iterations": 3,
        "iterations_per_sample": iterations,
        "sample_durations_nanoseconds": [str(value) for value in durations],
        "samples_per_second": list(rates),
        "median_per_second": statistics.median(rates),
    }


def _repository_file(
    relative: str,
    path: Path,
    repository_root: Path,
    evidence_root: Path,
) -> JsonObject:
    contents = path.read_bytes()
    evidence_path = _retain_fixture_bytes(contents, evidence_root)
    return {
        "executed_repository_relative_path": relative,
        "evidence_repository_relative_path": evidence_path.relative_to(repository_root).as_posix(),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "byte_count": str(len(contents)),
    }


def _absolute_file(path: Path, repository_root: Path, evidence_root: Path) -> JsonObject:
    contents = path.read_bytes()
    evidence_path = _retain_fixture_bytes(contents, evidence_root)
    return {
        "loaded_absolute_path": str(path),
        "evidence_repository_relative_path": evidence_path.relative_to(repository_root).as_posix(),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "byte_count": str(len(contents)),
    }


def _retain_fixture_bytes(contents: bytes, evidence_root: Path) -> Path:
    digest = hashlib.sha256(contents).hexdigest()
    destination = evidence_root / digest
    destination.write_bytes(contents)
    return destination


def _evidence_path(repository_root: Path, document: JsonObject) -> Path:
    return repository_root / cast(str, document["evidence_repository_relative_path"])


def _state_fields(document: JsonObject) -> tuple[str, ...]:
    fields = [
        cast(str, document["process_affinity_cpu_list"]),
        format(float(cast(int | float, document["load_average_1m"])), ".17g"),
    ]
    for raw_frequency in cast(list[JsonValue], document["frequencies"]):
        frequency = cast(JsonObject, raw_frequency)
        fields.extend(
            (
                str(frequency["cpu"]),
                cast(str, frequency["governor"]),
                cast(str, frequency["energy_performance_preference"]),
                cast(str, frequency["scaling_min_frequency_khz"]),
                cast(str, frequency["scaling_max_frequency_khz"]),
                cast(str, frequency["scaling_current_frequency_khz"]),
            )
        )
    return tuple(fields)


def _file_fields(document: JsonObject) -> tuple[str, str, str, str]:
    return (
        cast(str, document["loaded_absolute_path"]),
        cast(str, document["evidence_repository_relative_path"]),
        cast(str, document["sha256"]),
        cast(str, document["byte_count"]),
    )


def _source_byte(offset: int) -> int:
    return (offset * 131 + 17) & 0xFF


def _digest(fields: tuple[str, ...]) -> str:
    serialized = b"\0".join(field.encode() for field in fields) + b"\0"
    return hashlib.sha256(serialized).hexdigest()


def _object(document: JsonObject, name: str) -> JsonObject:
    return cast(JsonObject, document[name])
